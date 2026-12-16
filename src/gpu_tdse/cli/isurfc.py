"""gpu-tdse-isurfc: i-SURFC post-pass (projection onto exact Coulomb states).

Morales-Bredtmann-Patchkovskii 2016 Eqs. 17-19 with the Coulomb target; see
:mod:`gpu_tdse.postpass.isurfc` for the derivation and conventions.

Unlike ``gpu-tdse-isurfv`` this stage takes no t-SURFF amplitude: i-SURFC's
premise is ``a(t_x) = 0`` (no absorption before ``tau_p``), so the whole
amplitude is the resolvent term.  That premise, and the requirement that the
propagated potential be untruncated, are checked before any work is done.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

log = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gpu-tdse-isurfc",
        description="i-SURFC post-pass: infinite-time surface flux onto exact "
        "Coulomb scattering states.",
    )
    parser.add_argument(
        "--snapshot", type=Path, required=True, help="Path to phi_taup_snapshot.npy"
    )
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory")
    parser.add_argument(
        "--tau-p", type=float, required=True, help="Pulse end time (a.u.)"
    )
    parser.add_argument(
        "--axes-file",
        type=Path,
        default=None,
        help="Path to a pmd_axes.npz supplying the k (and theta/phi) grids. "
        "Optional: i-SURFC consumes no t-SURFF output, so with no axes file "
        "the grids are built from --k-min/--k-max/--k-N/--theta-N/--phi-N and "
        "written out as pmd_axes.npz. Pass this only to share a grid with an "
        "existing t-SURFF / i-SURFV run for a like-for-like comparison.",
    )
    # Own momentum / angle grid: an i-SURFC-only pipeline needs no t-SURFF
    # stage. Same dest names/construction as gpu-tdse-tsurff.
    parser.add_argument("--k-min", dest="k_min", type=float, default=0.02,
                        help="Momentum grid lower edge (ignored with --axes-file).")
    parser.add_argument("--k-max", dest="k_max", type=float, default=1.6,
                        help="Momentum grid upper edge (ignored with --axes-file).")
    parser.add_argument("--k-N", dest="k_N", type=int, default=320,
                        help="Momentum grid points (ignored with --axes-file).")
    parser.add_argument("--theta-N", dest="theta_N", type=int, default=1,
                        help="Polar rows (elliptical only). 1 (default) is the "
                             "theta=pi/2 polarization plane; >1 is "
                             "linspace(0, pi, theta_N).")
    parser.add_argument("--phi-N", dest="phi_N", type=int, default=240,
                        help="Azimuthal grid points on [0, 2pi) (elliptical only).")
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Propagation run directory holding run_config.json and "
        "norm_energy.npy for the precondition checks "
        "(default: parent of --snapshot).",
    )
    parser.add_argument(
        "--nuclear-charge",
        type=float,
        default=1.0,
        dest="nuclear_charge",
        help="Asymptotic charge Z seen by the outgoing electron; sets "
        "eta = -Z/k. Default 1.0 (neutral atom -> singly charged ion), "
        "correct for H and for every SAE atom in this repo.",
    )
    parser.add_argument(
        "--isurfc-imag-width-factor",
        type=float,
        default=1.0,
        help="Multiplies W_im for the post-pass resolvent solve only. The "
        "resolvent needs a nonzero Gamma to converge (Morales 2016 p.4: a "
        "'perfect absorber' is required even though no absorption occurs).",
    )
    parser.add_argument(
        "--save-partial-waves", action="store_true",
        help="Also save elliptical Coulomb amplitudes a_lm(k) for exact OAM "
        "accounting and later angular reconstruction (isurfc_a_lm.npy).",
    )
    parser.add_argument(
        "--isurfc-energy-chunk-size",
        type=int,
        default=64,
        help="Number of k-grid energies to batch per Numerov resolvent solve chunk.",
    )
    parser.add_argument(
        "--isurfc-tridiag-backend",
        choices=["cusparse", "raw"],
        default=None,
        help="Tridiagonal batch backend for the linear Numerov i-SURFC "
        "resolvent only. Elliptical runs always use the shared-l solver "
        "and reject this option. Default raw. Large batches downgrade "
        "to raw automatically: "
        "cuSPARSE gtsv2 wants ~9x the band data as scratch.",
    )
    parser.add_argument(
        "--absorption-tol",
        type=float,
        default=1.0e-3,
        help="Absolute fractional absorber norm loss ceiling (default 1e-3). "
        "Used ONLY for the norm_energy.npy fallback, when the snapshot norm "
        "is unavailable; see --max-absorbed-frac for the real gate.",
    )
    parser.add_argument(
        "--max-absorbed-frac",
        type=float,
        default=0.05,
        help="Absorbed norm allowed as a fraction of the IONISED yield "
        "1 - |<psi0|phi(tau_p)>|^2 (default 0.05). An absolute threshold "
        "cannot work: at 1e14 the ionised fraction is itself 1e-3..1e-2, so an "
        "absolute 1e-3 passes a run whose whole continuum was absorbed.",
    )
    parser.add_argument(
        "--ground-state",
        type=Path,
        default=None,
        help="psi_initial.npz for the ionised-fraction denominator "
        "(default: sibling of --snapshot).",
    )
    parser.add_argument(
        "--allow-absorbed-snapshot",
        action="store_true",
        help="Downgrade the absorption precondition to a warning.",
    )
    parser.add_argument(
        "--field-off-tol",
        type=float,
        default=1.0e-6,
        help="Maximum tolerated |A(tau_p)| / max|A| (default 1e-6). The "
        "resolvent continues field-free from tau_p (Morales Eq. 11), so a "
        "residual field there is a silent error. Note t_final = tau_p does "
        "NOT give A(tau_p) = 0 unless dt divides the pulse duration exactly "
        "-- see scripts/taup_grid.py.",
    )
    parser.add_argument(
        "--allow-residual-field",
        action="store_true",
        help="Downgrade the field-off / snapshot-time checks to warnings.",
    )
    parser.add_argument("--rl", type=float, required=True, help="Surface radius R_0")

    dw = parser.add_argument_group("distorted-wave (exact-SAE-continuum) target")
    dw.add_argument(
        "--distorted-wave",
        action="store_true",
        help="Project onto the exact SAE scattering state "
        "u_l = cos(delta_l) F_l + sin(delta_l) G_l instead of the pure Coulomb "
        "F_l, carrying the short-range (quantum-defect) phase delta_l. Requires "
        "a Tong-Lin --potential-json (has no effect and errors for hydrogen). "
        "Off => bit-identical pure-Coulomb i-SURFC.",
    )
    dw.add_argument(
        "--dw-r-c", dest="dw_r_c", type=float, default=None,
        help="Matching radius for delta_l (must be in the pure-Coulomb region "
        "and <= --rl). Default: auto from the potential's core decay.",
    )
    dw.add_argument(
        "--dw-dr", dest="dw_dr", type=float, default=0.005,
        help="Radial step for the SAE scattering integration (default 0.005).",
    )
    dw.add_argument(
        "--dw-l-core", dest="dw_l_core", type=int, default=None,
        help="Highest l to integrate for delta_l; higher l get delta=0. "
        "Default: auto-detect where delta_l is negligible.",
    )

    from gpu_tdse.cli.common import (
        add_atom_version_args,
        add_grid_args,
        add_iap_args,
        add_potential_args,
        add_radial_discretization_args,
    )

    add_grid_args(parser)  # includes --atom
    add_potential_args(parser)
    add_atom_version_args(parser)
    add_radial_discretization_args(parser)
    add_iap_args(parser)
    parser.add_argument(
        "--cutoff-Rco",
        type=float,
        default=None,
        help="Accepted for parity with the other post-pass CLIs. i-SURFC "
        "requires the untruncated potential, so passing a value is a hard "
        "error with no override -- use t-SURFF / i-SURFV on truncated runs.",
    )
    parser.add_argument(
        "--cutoff-smoothing",
        type=str,
        default="cosine",
        choices=["cosine", "linear", "qprop-linear"],
        help="Cutoff smoothing type (default cosine). Must match the "
        "propagation run.",
    )
    parser.add_argument(
        "--allow-no-cutoff",
        action="store_true",
        help="No-op accepted for parity with gpu-tdse-propagate / -isurfv.",
    )
    parser.add_argument(
        "--dtype", type=str, default="complex128", choices=["complex64", "complex128"]
    )
    parser.add_argument(
        "--polarisation",
        choices=["linear", "elliptical"],
        default="linear",
        help="linear (fixed-m, per-l a_l(k)) or elliptical (full multi-m "
        "directional b(k,theta,phi), including snapshots driven by xyz fields). "
        "Use theta-N > 1 to sample outside the xy plane.",
    )
    parser.add_argument(
        "--postpass-precision",
        choices=("c128", "c64"),
        default="c128",
        help="Linear-algebra precision for the resolvent solve (linear path "
        "only; default c128).",
    )
    parser.add_argument(
        "--l-min",
        type=int,
        default=0,
        dest="l_min",
        help="Elliptical only: restrict the spherical-harmonic expansion to "
        "l >= l_min (default 0 = all).",
    )
    return parser


def _load_preconditions(args) -> dict:
    """Read run_config.json / norm_energy.npy and enforce the i-SURFC premises."""
    import numpy as np

    from gpu_tdse.postpass.isurfc import (
        check_isurfc_preconditions,
        check_tau_p_field_off,
    )

    run_dir = Path(args.run_dir) if args.run_dir else Path(args.snapshot).parent

    cfg_path = run_dir / "run_config.json"
    run_config = json.loads(cfg_path.read_text()) if cfg_path.exists() else None

    norm_path = run_dir / "norm_energy.npy"
    norm_trace = np.load(norm_path) if norm_path.exists() else None

    # The snapshot's own norm is the absorption probe: it is the state
    # actually being projected, and the wavefunction norm is conserved
    # except for the absorber, so snapshot norm^2 = 1 means nothing was
    # absorbed. The ground-state overlap sets the scale the loss is judged
    # against (absorbed / ionised, not absorbed / 1).
    from gpu_tdse.postpass._postpass_common import (
        default_ground_state,
        measure_snapshot_absorption,
    )

    measured = measure_snapshot_absorption(
        args.snapshot,
        float(args.rmax) / float(args.Nr),
        args.ground_state or default_ground_state(args.snapshot),
    )

    report = check_isurfc_preconditions(
        run_config,
        norm_trace,
        cli_cutoff_Rco=getattr(args, "cutoff_Rco", None),
        snapshot_norm2=measured["snapshot_norm2"],
        ground_overlap2=measured["ground_overlap2"],
        absorption_tol=float(args.absorption_tol),
        max_loss_frac=float(args.max_absorbed_frac),
        allow_absorbed=bool(args.allow_absorbed_snapshot),
        tau_p=getattr(args, "tau_p", None),
    )

    # tau_p must be the field-off SNAPSHOT time; checked against the run's
    # own arrays.
    t_path = run_dir / "t_arr.npy"
    t_arr = np.load(t_path) if t_path.exists() else None
    comps = []
    for name in ("A_x_t.npy", "A_y_t.npy", "A_t.npy"):
        f = run_dir / name
        if f.exists():
            comps.append(np.load(f))
    if t_arr is None:
        log.warning(
            "t_arr.npy not found at %s; cannot verify that tau_p is the "
            "field-off snapshot time (the resolvent assumes a field-free "
            "continuation from tau_p).",
            t_path,
        )
    elif not comps:
        log.warning(
            "no A_*.npy found in %s; cannot verify |A(tau_p)| = 0.", run_dir
        )
    report.update(
        check_tau_p_field_off(
            t_arr,
            comps or None,
            float(args.tau_p),
            field_off_tol=float(args.field_off_tol),
            allow_residual_field=bool(args.allow_residual_field),
        )
    )
    return report


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.polarisation == "elliptical" and args.isurfc_tridiag_backend is not None:
        parser.error("--isurfc-tridiag-backend is only valid for linear polarisation")

    import time as _time

    import numpy as np

    from gpu_tdse.cli.common import build_run_context, postpass_theta_grid
    from gpu_tdse.cli.common import timing_lmax
    from gpu_tdse.io import write_timing
    from gpu_tdse.postpass.isurfc import run_isurfc, run_isurfc_elliptical

    t0 = _time.perf_counter()
    preconditions = _load_preconditions(args)

    ctx = build_run_context(args, want_iap=True, want_dV_dr=False)
    ga = ctx.ga
    V_radial = ctx.V_radial

    distorted_wave = None
    if getattr(args, "distorted_wave", False):
        from gpu_tdse.postpass.sae_scattering import DistortedWaveSpec
        if getattr(args, "potential_json", None) is None:
            raise SystemExit(
                "--distorted-wave requires a Tong-Lin --potential-json (the "
                "short-range phase shift delta_l is defined by the model "
                "potential; hydrogen is pure Coulomb, delta_l = 0)."
            )
        distorted_wave = DistortedWaveSpec.from_json(
            str(args.potential_json), r_c=args.dw_r_c, dr=args.dw_dr,
            l_core=args.dw_l_core,
        )
        if args.rl < distorted_wave.r_c:
            raise SystemExit(
                f"--rl ({args.rl}) is below the distorted-wave matching radius "
                f"r_c ({distorted_wave.r_c:.1f}); the surface must be in the "
                "pure-Coulomb region. Increase --rl or set a smaller --dw-r-c."
            )
        print(f"[isurfc] distorted-wave target: Z_eff="
              f"{distorted_wave.coeffs.Z_eff:.0f}, r_c={distorted_wave.r_c:.1f}",
              flush=True)
    # Field-free resolvent: the operator must not carry the IAP — the
    # post-pass absorber is built separately inside run_isurfc.
    radial_operator = ctx.radial_operator_itp

    j_l = int(round(args.rl / ga.dr)) - 1

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.axes_file is not None:
        if not Path(args.axes_file).exists():
            raise FileNotFoundError(f"--axes-file not found: {args.axes_file}")
        axes = np.load(args.axes_file)
        k_arr = axes["k"] if "k" in axes.files else axes["k_arr"]
        theta_grid = (
            axes["theta"] if "theta" in axes.files
            else axes["theta_arr"] if "theta_arr" in axes.files else None
        )
        phi_grid = (
            axes["phi"] if "phi" in axes.files
            else axes["phi_arr"] if "phi_arr" in axes.files else None
        )
        if args.polarisation == "elliptical" and (
            theta_grid is None or phi_grid is None
        ):
            raise ValueError(
                f"--axes-file {args.axes_file} carries no theta/phi grid, which "
                "the elliptical path needs; drop the flag to build one from "
                "--theta-N / --phi-N."
            )
        print(f"[isurfc] axes from {args.axes_file}", flush=True)
    else:
        # i-SURFC consumes no t-SURFF output; build the grid ourselves.
        k_arr = np.linspace(args.k_min, args.k_max, args.k_N)
        theta_grid = postpass_theta_grid(args.polarisation, args.theta_N)
        phi_grid = np.linspace(0.0, 2.0 * np.pi, int(args.phi_N), endpoint=False)
        # Key order matches the t-SURFF / pmd writer (k, theta, phi, E) so
        # downstream loaders see a consistent axes layout across methods.
        np.savez(
            args.out_dir / "pmd_axes.npz",
            k_arr=k_arr,
            theta_arr=theta_grid,
            phi_arr=phi_grid,
            E_arr=k_arr**2 / 2.0,
        )
        print(
            f"[isurfc] own grid: k {args.k_min}..{args.k_max} x {args.k_N}"
            + (f", theta {args.theta_N}, phi {args.phi_N}"
               if args.polarisation == "elliptical" else ""),
            flush=True,
        )

    if args.polarisation == "elliptical":
        run_isurfc_elliptical(
            args.snapshot,
            ga,
            V_radial,
            k_arr,
            theta_grid,
            phi_grid,
            args.rl,
            j_l,
            args.tau_p,
            args.nuclear_charge,
            args.out_dir,
            radial_operator=radial_operator,
            imag_width_factor=args.isurfc_imag_width_factor,
            R_im=args.R_im,
            W_im=args.W_im,
            V_im_max=args.V_im_max,
            energy_chunk_size=args.isurfc_energy_chunk_size,
            l_min=args.l_min,
            save_partial_waves=args.save_partial_waves,
            preconditions=preconditions,
            distorted_wave=distorted_wave,
        )
        write_timing(
            args.out_dir,
            {
                "stage": "isurfc",
                "wall_time_s": _time.perf_counter() - t0,
                "polarisation": "elliptical",
                "lmax": timing_lmax(ga),
                "R_0": float(args.rl),
                "j_l": int(j_l),
                "tau_p": float(args.tau_p),
                "Z": float(args.nuclear_charge),
                "k_N": int(len(k_arr)),
                "theta_N": int(len(theta_grid)),
                "phi_N": int(len(phi_grid)),
                "resolvent_backend": "shared-l",
                "l_min": args.l_min,
            },
        )
        print(f"i-SURFC (elliptical) done. Output in {args.out_dir}")
        return

    run_isurfc(
        args.snapshot,
        ga,
        V_radial,
        k_arr,
        args.rl,
        j_l,
        args.tau_p,
        args.nuclear_charge,
        args.out_dir,
        radial_operator=radial_operator,
        imag_width_factor=args.isurfc_imag_width_factor,
        R_im=args.R_im,
        W_im=args.W_im,
        V_im_max=args.V_im_max,
        energy_chunk_size=args.isurfc_energy_chunk_size,
        tridiag_backend=args.isurfc_tridiag_backend,
        precision=args.postpass_precision,
        preconditions=preconditions,
        distorted_wave=distorted_wave,
    )
    write_timing(
        args.out_dir,
        {
            "stage": "isurfc",
            "wall_time_s": _time.perf_counter() - t0,
            "polarisation": "linear",
            "lmax": timing_lmax(ga),
            "R_0": float(args.rl),
            "j_l": int(j_l),
            "tau_p": float(args.tau_p),
            "Z": float(args.nuclear_charge),
            "k_N": int(len(k_arr)),
            "tridiag_backend": args.isurfc_tridiag_backend,
            "energy_chunk_size": args.isurfc_energy_chunk_size,
            "precision": args.postpass_precision,
        },
    )
    print(f"i-SURFC done. Output in {args.out_dir}")


if __name__ == "__main__":
    main()
