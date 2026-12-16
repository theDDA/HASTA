"""gpu-tdse-isurfv: i-SURFV post-pass for slow-electron PES correction."""

from __future__ import annotations
import argparse
import json
import logging
from pathlib import Path

from gpu_tdse.postpass._postpass_common import require_snapshot_at_tau_p

log = logging.getLogger(__name__)



def _load_run_config_beside(snapshot_path) -> dict | None:
    """Parse the run_config.json sitting beside a snapshot; None if absent."""
    cfg_path = Path(snapshot_path).parent / "run_config.json"
    if not cfg_path.exists():
        return None
    try:
        return json.loads(cfg_path.read_text())
    except (OSError, ValueError):
        return None

def _frozen_alpha_p(args, tau_p: float) -> float:
    """Return the frozen net displacement alpha_z(tau_p) = int_0^tau_p A_z dt.

    Prefers an explicit ``--alpha-p`` override; otherwise integrates A_z(t) from
    ``--A-file`` (or the ``A_t.npy`` sibling of ``--snapshot``) against
    ``t_arr.npy`` up to tau_p. Returns 0.0 when no field data is available (the
    legacy behaviour, exact for symmetric pulses with zero net excursion).
    """
    import numpy as np

    if getattr(args, "alpha_p", None) is not None:
        return float(args.alpha_p)

    a_file = getattr(args, "A_file", None)
    if a_file is None:
        a_file = Path(args.snapshot).parent / "A_t.npy"
    t_file = Path(a_file).parent / "t_arr.npy"
    if not (Path(a_file).exists() and t_file.exists()):
        log.warning(
            "No A_t.npy/t_arr.npy found near %s and no --alpha-p given; assuming "
            "alpha_z(tau_p)=0 (correct only for symmetric pulses with zero net "
            "excursion). Pass --A-file or --alpha-p for asymmetric/THz fields.",
            args.snapshot,
        )
        return 0.0
    A = np.load(a_file).astype(np.float64).reshape(-1)
    t = np.load(t_file).astype(np.float64).reshape(-1)
    n = min(A.shape[0], t.shape[0])
    A, t = A[:n], t[:n]
    mask = t <= float(tau_p) + 1e-9
    if mask.sum() < 2:
        return 0.0
    Am, tm = A[mask], t[mask]
    return float(np.sum(0.5 * (Am[1:] + Am[:-1]) * np.diff(tm)))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gpu-tdse-isurfv",
        description="i-SURFV amplitude correction post-pass.",
    )
    parser.add_argument(
        "--snapshot", type=Path, required=True, help="Path to phi_taup_snapshot.npy"
    )
    parser.add_argument(
        "--tsurff-amplitude",
        type=Path,
        required=True,
        help="Path to tsurff_amplitude.npy",
    )
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory")
    parser.add_argument(
        "--tau-p", type=float, required=True, help="Pulse end time (a.u.)"
    )
    parser.add_argument(
        "--axes-file",
        type=Path,
        default=None,
        help="Path to pmd_axes.npz (default: sibling of --tsurff-amplitude)",
    )
    parser.add_argument(
        "--A-file",
        type=Path,
        default=None,
        help="Path to A_t.npy (linear A_z(t)); used with t_arr.npy to compute "
        "the frozen displacement alpha_z(tau_p) for the directional Volkov "
        "phase. Default: A_t.npy sibling of --snapshot.",
    )
    parser.add_argument(
        "--alpha-p",
        type=float,
        default=None,
        help="Explicit frozen displacement alpha_z(tau_p) (a.u.), overriding "
        "the value computed from --A-file. Set 0 to force the legacy l-basis "
        "add (no directional Volkov phase).",
    )
    parser.add_argument(
        "--isurfv-imag-width-factor",
        type=float,
        default=1.0,
        help="Multiplies W_im for the post-pass resolvent solve only "
        "(not the propagation IAP). "
        "Tulsky-Bauer 2020 recommend ~10 for low-energy ring suppression.",
    )
    parser.add_argument(
        "--isurfv-energy-chunk-size",
        type=int,
        default=128,
        help="Number of k-grid energies to batch per Numerov resolvent solve chunk.",
    )
    parser.add_argument(
        "--isurfv-tridiag-backend",
        choices=["cusparse", "raw"],
        default=None,
        help="Tridiagonal batch backend for the linear Numerov i-SURFV "
        "resolvent only. Elliptical runs always use the shared-l solver "
        "and reject this option. Default raw. Large batches downgrade "
        "to raw automatically: "
        "cuSPARSE gtsv2 wants ~9x the band data as scratch.",
    )
    parser.add_argument("--rl", type=float, required=True, help="Surface radius R_l")
    # Grid args needed to reconstruct the Hamiltonian
    from gpu_tdse.cli.common import (
        add_atom_version_args,
        add_grid_args,
        add_iap_args,
        add_radial_discretization_args,
        add_potential_args,
    )

    add_grid_args(parser)  # includes --atom
    add_potential_args(parser)
    add_atom_version_args(parser)
    add_radial_discretization_args(parser)
    add_iap_args(parser)
    # Cutoff potential (must match the propagation run)
    parser.add_argument(
        "--cutoff-Rco",
        type=float,
        default=None,
        help="Coulomb cutoff radius used during propagation (a.u.)",
    )
    parser.add_argument(
        "--cutoff-smoothing",
        type=str,
        default="cosine",
        choices=["cosine", "linear", "qprop-linear"],
        help="Cutoff smoothing type (default cosine). "
        "Must match the propagation run.",
    )
    parser.add_argument(
        "--allow-no-cutoff",
        action="store_true",
        help="No-op accepted for parity with gpu-tdse-propagate; isurfv has no "
        "hard guard against missing --cutoff-Rco. Present so suite scripts can "
        "pass the same rco_cli_args fragment to both CLIs.",
    )
    parser.add_argument(
        "--dtype", type=str, default="complex128", choices=["complex64", "complex128"]
    )
    parser.add_argument(
        "--polarisation",
        choices=["linear", "elliptical"],
        default="linear",
        help="linear (z, per-l a_l(k)) or elliptical (xy-plane, multi-m "
        "directional b(k,theta,phi)).  Elliptical reads theta/phi from "
        "pmd_axes.npz, the directional amplitude from --tsurff-amplitude, and "
        "alpha_{x,y}(tau_p) from --surface-buffer.",
    )
    parser.add_argument(
        "--surface-buffer",
        type=Path,
        default=None,
        help="Elliptical only: surface_buffer.h5 to read alpha_x/y(tau_p) from "
        "(default: sibling 'surface_buffer.h5' of --tsurff-amplitude).",
    )
    parser.add_argument(
        "--postpass-precision",
        choices=("c128", "c64"),
        default="c128",
        help=(
            "Linear-algebra precision for the i-SURFV resolvent solve "
            "(default c128). With c64 the batched tridiagonal resolvent "
            "solve and its bands run in complex64 via cuSPARSE "
            "cgtsv2StridedBatch (the raw Doolittle kernels are c128-only); "
            "the surface values are upcast back to complex128 before "
            "amplitude assembly so the written correction is unchanged in "
            "dtype."
        ),
    )
    parser.add_argument(
        "--l-min",
        type=int,
        default=0,
        dest="l_min",
        help="Elliptical only: restrict the spherical-harmonic expansion to "
        "angular momenta l >= l_min (default 0 = all). The t-SURFF amplitude "
        "must be built with the same cut; use --l-min 4 for the Maxwell et al. "
        "2021 'l > 3' convention that suppresses low-l resonant intermediate "
        "state population.",
    )
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.polarisation == "elliptical" and args.isurfv_tridiag_backend is not None:
        parser.error("--isurfv-tridiag-backend is only valid for linear polarisation")

    import time as _time

    import numpy as np
    from gpu_tdse.cli.common import build_run_context
    from gpu_tdse.cli.common import timing_lmax
    from gpu_tdse.io import write_timing
    from gpu_tdse.postpass.isurfv import run_isurfv

    t0 = _time.perf_counter()
    ctx = build_run_context(args, want_iap=True, want_dV_dr=False)
    ga = ctx.ga
    V_radial = ctx.V_radial
    V_im = ctx.V_im
    # Field-free resolvent solve: V_im is applied separately inside
    # run_isurfv, so it must not be baked into the reconstructed operator.
    radial_operator = ctx.radial_operator_itp

    j_l = int(round(args.rl / ga.dr)) - 1
    # Snap R_l to the sampled grid point r[j_l]=(j_l+1)*dr so the resolvent
    # and the Volkov Bessel bracket are evaluated at the same radius.
    R_l_grid = (j_l + 1) * ga.dr
    if abs(R_l_grid - args.rl) > 1e-9 * max(1.0, abs(args.rl)):
        import warnings

        warnings.warn(
            f"--rl {args.rl} is not grid-aligned (dr={ga.dr}); snapping the "
            f"surface radius to r[j_l]={R_l_grid} so i-SURFV samples and "
            "evaluates the Bessel bracket at the same radius. Pass an --rl that "
            "is an integer multiple of dr to avoid this.",
            stacklevel=2,
        )
    args.rl = R_l_grid

    axes_path = args.axes_file or (Path(args.tsurff_amplitude).parent / "pmd_axes.npz")
    if not Path(axes_path).exists():
        raise FileNotFoundError(
            f"pmd_axes.npz not found at {axes_path}; run gpu-tdse-tsurff first or pass --axes-file."
        )
    axes = np.load(axes_path)
    a_tsurff = np.load(args.tsurff_amplitude)

    # The snapshot is psi at the END of the propagation unless --snapshot-at
    # moved it; verify it was taken at tau_p rather than silently scoring a
    # wrong spectrum.
    snapshot_check = require_snapshot_at_tau_p(
        _load_run_config_beside(args.snapshot), args.tau_p, method="i-SURFV"
    )

    # i-SURFV supplies the exact field-free tail of the surface-flux integral
    # (Tulsky-Bauer 2020 Eq. 11/17/19; Morales 2016 Eqs. 14-19), so the
    # t-SURFF part must be the unwindowed integral to tau_p. The half-Hanning
    # window (Mosert-Bauer 2016 Eq. 16) is incompatible and would mis-sum the
    # two amplitudes.
    if "apply_half_hanning" in axes.files and bool(axes["apply_half_hanning"]):
        raise ValueError(
            f"The t-SURFF amplitude at {args.tsurff_amplitude} was computed WITH "
            "the half-Hanning window (pmd_axes.npz: apply_half_hanning=True), "
            "which is incompatible with the i-SURFV exact tail. Re-run "
            "gpu-tdse-tsurff with --no-half-hanning before running i-SURFV."
        )

    if args.polarisation == "elliptical":
        from gpu_tdse.postpass.isurfv import run_isurfv_elliptical

        # Accept both the current '*_arr' keys and the older short keys.
        k_arr = axes["k"] if "k" in axes.files else axes["k_arr"]
        theta_grid = axes["theta"] if "theta" in axes.files else axes["theta_arr"]
        phi_grid = axes["phi"] if "phi" in axes.files else axes["phi_arr"]
        assert len(k_arr) == a_tsurff.shape[0], (
            f"k length {len(k_arr)} != directional amplitude axis-0 "
            f"{a_tsurff.shape[0]}"
        )

        # alpha_{x,y}(tau_p): frozen drift at pulse end, read from the buffer.
        import h5py

        buf_path = args.surface_buffer or (
            Path(args.tsurff_amplitude).parent / "surface_buffer.h5"
        )
        if not Path(buf_path).exists():
            raise FileNotFoundError(
                f"surface_buffer.h5 not found at {buf_path}; pass --surface-buffer."
            )
        with h5py.File(buf_path, "r") as f:
            t_buf = np.asarray(f["surface_t"][...], dtype=np.float64)
            ax_buf = np.asarray(f["alpha_x_t"][...], dtype=np.float64)
            ay_buf = np.asarray(f["alpha_y_t"][...], dtype=np.float64)
            A_x_buf = (
                np.asarray(f["A_x_t"][...], dtype=np.float64)
                if "A_x_t" in f
                else None
            )
            A_y_buf = (
                np.asarray(f["A_y_t"][...], dtype=np.float64)
                if "A_y_t" in f
                else None
            )
        idx_p = int(np.argmin(np.abs(t_buf - float(args.tau_p))))
        alpha_x_p = float(ax_buf[idx_p])
        alpha_y_p = float(ay_buf[idx_p])
        A_x_p = None if A_x_buf is None else float(A_x_buf[idx_p])
        A_y_p = None if A_y_buf is None else float(A_y_buf[idx_p])
        print(
            f"[isurfv-elliptical] tau_p={args.tau_p:.3f} -> buffer t={t_buf[idx_p]:.3f} "
            f"alpha=({alpha_x_p:.4f},{alpha_y_p:.4f})  "
            f"b shape={a_tsurff.shape}",
            flush=True,
        )
        run_isurfv_elliptical(
            args.snapshot,
            args.tsurff_amplitude,
            ga,
            V_radial,
            V_im,
            k_arr,
            theta_grid,
            phi_grid,
            args.rl,
            j_l,
            args.tau_p,
            alpha_x_p,
            alpha_y_p,
            args.out_dir,
            radial_operator=radial_operator,
            A_x_p=A_x_p,
            A_y_p=A_y_p,
            imag_width_factor=args.isurfv_imag_width_factor,
            R_im=args.R_im,
            W_im=args.W_im,
            V_im_max=args.V_im_max,
            energy_chunk_size=args.isurfv_energy_chunk_size,
            l_min=args.l_min,
        )
        write_timing(
            args.out_dir,
            {
                "stage": "isurfv",
                "wall_time_s": _time.perf_counter() - t0,
                "polarisation": "elliptical",
                "lmax": timing_lmax(ga),
                "R_l": float(args.rl),
                "j_l": int(j_l),
                "tau_p": float(args.tau_p),
                **snapshot_check,
                "k_N": int(len(k_arr)),
                "theta_N": int(len(theta_grid)),
                "phi_N": int(len(phi_grid)),
                "resolvent_backend": "shared-l",
                "l_min": args.l_min,
            },
        )
        print(f"i-SURFV (elliptical) done. Output in {args.out_dir}")
        return

    k_arr = axes["k_arr"]
    assert (
        len(k_arr) == a_tsurff.shape[0]
    ), f"k_arr length {len(k_arr)} != t-SURFF amplitude axis-0 {a_tsurff.shape[0]}"

    # Frozen displacement alpha_z(tau_p) = int_0^tau_p A_z dt carries the
    # directional Volkov phase exp(i k alpha_p cos theta) (Mosert-Bauer 2016
    # Eq. 18/26); ~0 for symmetric pulses, nonzero for asymmetric/THz fields.
    alpha_p = _frozen_alpha_p(args, float(args.tau_p))
    if alpha_p != 0.0:
        print(f"[isurfv] frozen alpha_z(tau_p) = {alpha_p:.6f} a.u. "
              "(directional Volkov phase applied)")

    run_isurfv(
        args.snapshot,
        args.tsurff_amplitude,
        ga,
        V_radial,
        V_im,
        k_arr,
        args.rl,
        j_l,
        args.tau_p,
        args.out_dir,
        radial_operator=radial_operator,
        imag_width_factor=args.isurfv_imag_width_factor,
        R_im=args.R_im,
        W_im=args.W_im,
        V_im_max=args.V_im_max,
        energy_chunk_size=args.isurfv_energy_chunk_size,
        tridiag_backend=args.isurfv_tridiag_backend,
        precision=args.postpass_precision,
        alpha_p=alpha_p,
        m=int(getattr(args, "m", 0)),
    )
    write_timing(
        args.out_dir,
        {
            "stage": "isurfv",
            "wall_time_s": _time.perf_counter() - t0,
            "polarisation": "linear",
            "lmax": timing_lmax(ga),
            "R_l": float(args.rl),
            "j_l": int(j_l),
            "tau_p": float(args.tau_p),
            **snapshot_check,
            "k_N": int(len(k_arr)),
            "tridiag_backend": args.isurfv_tridiag_backend,
            "energy_chunk_size": args.isurfv_energy_chunk_size,
            "precision": args.postpass_precision,
        },
    )
    print(f"i-SURFV done. Output in {args.out_dir}")


if __name__ == "__main__":
    main()
