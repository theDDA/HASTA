"""gpu-tdse-tsurff: t-SURFF spectral post-pass."""

from __future__ import annotations
import argparse
import json
import logging
from pathlib import Path
import numpy as np

log = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gpu-tdse-tsurff",
        description=(
            "Compute t-SURFF partial-wave amplitudes a_{l,m}(k) from the "
            "surface buffer via scheme-1. Output drops in to pmd.py's "
            "chi = Sum_l a_l Y_{l,m} reconstruction."
        ),
    )
    parser.add_argument(
        "--buffer", type=Path, required=True, help="Path to surface_buffer.h5"
    )
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory")
    parser.add_argument(
        "--k-min",
        type=float,
        default=0.05,
        help="Minimum momentum (a.u., default 0.05)",
    )
    parser.add_argument(
        "--k-max", type=float, default=3.0, help="Maximum momentum (a.u., default 3.0)"
    )
    parser.add_argument(
        "--k-N", type=int, default=500, help="Number of k points (default 500)"
    )
    parser.add_argument(
        "--k-scheme",
        choices=["linspace", "qprop-scheme1"],
        default="linspace",
        help="Momentum-grid convention. 'linspace' (default): "
        "np.linspace(k_min, k_max, k_N). 'qprop-scheme1': Qprop's "
        "delta-k-scheme=1 grid k_i = i*k_max/k_N (i=0..k_N-1, from 0, "
        "k_max exclusive; k_min is ignored) -- matches the Qprop reference "
        "grid exactly so the 1:1 PES/PMD comparison needs no k-interpolation.",
    )
    parser.add_argument(
        "--A-file", type=Path, default=None, help="Path to A_t numpy array (.npy)."
    )
    parser.add_argument(
        "--alpha-file",
        type=Path,
        default=None,
        help="Path to analytic alpha_t numpy array (.npy).",
    )
    parser.add_argument(
        "--alpha-mode",
        choices=("auto", "analytic", "file", "trapezoid"),
        default="auto",
        help=(
            "Alpha source. auto prefers --alpha-file/adjacent alpha_t.npy, "
            "then supported run_config metadata, then legacy trapezoid."
        ),
    )
    parser.add_argument(
        "--field-free",
        action="store_true",
        default=False,
        help="Run post-pass with A(t) ≡ 0 (no vector potential).",
    )
    parser.add_argument(
        "--t-max",
        type=float,
        default=None,
        help="Only integrate surface samples with t <= this value in a.u.",
    )
    parser.add_argument(
        "--cycles-max",
        type=float,
        default=None,
        help="Only integrate surface samples with t <= cycles-max * T_L from run_config.",
    )
    parser.add_argument(
        "--m",
        type=int,
        default=None,
        help=(
            "Fixed magnetic quantum number in the surface buffer. If omitted, "
            "the m stored in the buffer (HDF5 attr) is used; if given, it must "
            "match the buffer's m (mismatch is a hard error). Falls back to 0 "
            "for legacy buffers that do not record m."
        ),
    )
    parser.add_argument(
        "--n-theta",
        type=int,
        default=361,
        help=(
            "Theta grid size for the angular projection "
            "(default 361, matches Qprop polar grid)."
        ),
    )
    parser.add_argument(
        "--chunk-k",
        type=int,
        default=None,
        help="GPU k-tile chunk size (default: 256).",
    )
    parser.add_argument(
        "--chunk-t",
        type=int,
        default=None,
        help=(
            "ELLIPTICAL scheme-1 time-axis slab size: stream the surface "
            "buffer disk->VRAM in [t0:t1] slabs instead of materialising "
            "the full (NLM, N_t) host arrays (byte-identical, see "
            "tsurff_amplitude_elliptical_scheme1). Bounds host RAM and "
            "pinned-transfer size — needed for long windows on small-RAM "
            "or memlock-capped hosts. Default: no slabbing."
        ),
    )
    parser.add_argument(
        "--tsurff-theta-batch",
        type=int,
        default=None,
        help=(
            "scheme-1 linear theta-block size for the batched GEMM path. "
            "None = memory-aware auto (default, faster on launch-bound "
            "buffers); 1 = legacy per-theta loop; N>1 pins the block size. "
            "Numerically identical to the per-theta path (rel-L2 <= 1e-12)."
        ),
    )
    parser.add_argument(
        "--theta-N",
        type=int,
        default=1,
        help=(
            "Polar rows for the ELLIPTICAL directional amplitude "
            "b(k, theta, phi). 1 (default) is the theta=pi/2 polarization "
            "plane -- the only row an xy-plane field populates; >1 is "
            "linspace(0, pi, theta_N) for a theta-resolved cube. Cost is "
            "linear in theta_N. Ignored for linear buffers."
        ),
    )
    parser.add_argument(
        "--phi-N",
        type=int,
        default=72,
        help=(
            "Number of azimuthal samples for the ELLIPTICAL directional "
            "amplitude b(k, theta, phi); spacing is set by --phi-scheme. "
            "Ignored for linear buffers (default 72)."
        ),
    )
    parser.add_argument(
        "--phi-scheme",
        choices=("periodic", "endpoint-inclusive"),
        default="periodic",
        help="Azimuthal-grid convention for elliptical buffers: periodic "
        "(default) samples [0, 2pi); endpoint-inclusive samples [0, 2pi] "
        "including the duplicate direction at 2pi, matching Qprop. "
        "Ignored for linear buffers.",
    )
    parser.add_argument(
        "--pmd-from-b-direct",
        action="store_true",
        default=False,
        help=(
            "Cone-free PMD path (scheme-1 only, opt-in). Build the PMD "
            "directly from the scheme-1 directional amplitude b(k, theta) as "
            "sqrt(2E)|b|^2 and write pmd.npy + pmd_axes.npz (with theta_arr) "
            "into --out-dir, bypassing the a_l projection -> Y_{l,m} "
            "reconstruction round-trip that re-imports the angular-Nyquist "
            "cone at k >~ (lmax+1)/R_l. The PMD theta grid is the scheme-1 "
            "--n-theta quadrature grid; the resulting pmd.npy is drop-in for "
            "gpu-tdse-pmd-combine and PES integration. The a_l amplitude "
            "(tsurff_amplitude.npy) and PES (pes_tsurff.npy) are still "
            "written, so the default gpu-tdse-pmd path remains available."
        ),
    )
    parser.add_argument(
        "--no-half-hanning",
        dest="apply_half_hanning",
        action="store_false",
        default=True,
        help=(
            "Disable Mosert-Bauer half-Hanning tail window. "
            "Required for i-SURFV (tsurff-version=2) parity."
        ),
    )
    parser.add_argument(
        "--postpass-precision",
        choices=("c128", "c64"),
        default="c128",
        help=(
            "Linear-algebra precision for the t-SURFF post-pass "
            "(default c128). With c64 the dominant scheme-1 GEMMs run in "
            "complex64 (cgemm) for the accuracy-vs-performance study; the "
            "returned amplitude is upcast back to complex128 so dP/dE and "
            "PMD consumers are unchanged. Applies to both the linear and the "
            "elliptical scheme-1 amplitude."
        ),
    )
    return parser


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = build_parser()
    args = parser.parse_args(argv)

    import time as _time

    t0 = _time.perf_counter()

    import cupy as cp
    import h5py
    from gpu_tdse.io import write_timing
    from gpu_tdse.postpass.tsurff import (
        tsurff_amplitude_scheme1,
        alpha_of_t,
        pes_from_amplitude,
    )
    from gpu_tdse.pulses import LinearPulse, build_linear_alpha

    def _align_time_array(arr, name: str):
        arr = np.asarray(arr, dtype=np.float64)
        if len(arr) == N_t_buffer + 1:
            arr = arr[1:]  # drop t=t0 if propagation stored t0..tN
        if len(arr) != N_t_buffer:
            raise ValueError(
                f"{name} length {len(arr)} incompatible with surface_t length {N_t_buffer}"
            )
        return arr

    def _run_config_path():
        path = args.buffer.parent / "run_config.json"
        return path if path.exists() else None

    def _linear_pulse_from_run_config(config: dict):
        from gpu_tdse.pulses import envelope_has_analytic_alpha

        envelope = config.get("envelope")
        if not envelope_has_analytic_alpha(envelope):
            raise NotImplementedError(
                f"no closed-form alpha(t) for envelope {envelope!r}; add one to "
                "gpu_tdse.pulses._ALPHA_BY_ENVELOPE to get it"
            )
        try:
            omega = float(config["omega0_au"])
        except KeyError as exc:
            raise KeyError("run_config.json missing omega0_au") from exc

        if config.get("E0_au") is not None:
            E0 = float(config["E0_au"])
        elif config.get("Up_au") is not None:
            E0 = float(np.sqrt(4.0 * float(config["Up_au"]) * omega**2))
        elif config.get("intensity_Wcm2") is not None:
            from gpu_tdse.pulses import Ia

            E0 = float(np.sqrt(float(config["intensity_Wcm2"]) / Ia))
        else:
            raise KeyError("run_config.json missing E0_au, Up_au, and intensity_Wcm2")

        pulse = LinearPulse.from_au(
            omega, E0, float(config["Ndur"]), float(config.get("cep", 0.0))
        )
        pulse.ramp_cycles = float(config.get("ramp_cycles", 2.0))
        laser2_spec = config.get("laser2")
        if laser2_spec in (None, "None"):
            laser2 = None
        else:
            if config.get("delay_convention") != "laser_start_minus_laser2_start_TL":
                raise NotImplementedError(
                    "analytic alpha from run_config requires "
                    "delay_convention='laser_start_minus_laser2_start_TL' for a second pulse"
                )
            if len(laser2_spec) != 4:
                raise ValueError(
                    "run_config.json laser2 must be [lambda_nm, I_Wcm2, N_cycles, phi]"
                )
            laser2 = LinearPulse(
                float(laser2_spec[0]),
                float(laser2_spec[1]),
                float(laser2_spec[2]),
                float(laser2_spec[3]),
            )
            laser2.ramp_cycles = float(config.get("laser2_ramp_cycles", 2.0))
        delay_TL = float(config.get("delay", 0.0))
        # Old run_configs without the key behave as 0.0 (unshifted laser).
        laser_start_TL = float(config.get("laser_start_TL", 0.0))
        return pulse, envelope, laser2, delay_TL, laser_start_TL

    def _analytic_alpha_from_run_config():
        config_path = _run_config_path()
        if config_path is None:
            raise FileNotFoundError("run_config.json not found next to surface buffer")
        config = json.loads(config_path.read_text())
        pulse, envelope, laser2, delay_TL, laser_start_TL = _linear_pulse_from_run_config(
            config
        )
        alpha = build_linear_alpha(
            surface_t,
            pulse,
            envelope=envelope,
            laser2=laser2,
            laser2_envelope=config.get("laser2_envelope", "sin2"),
            delay_TL=delay_TL,
            laser_start_TL=laser_start_TL,
        )
        if hasattr(alpha, "get"):
            alpha = alpha.get()
        log.info(f"Using analytic alpha(t) reconstructed from {config_path}")
        return np.asarray(alpha, dtype=np.float64)

    # Load surface buffer metadata
    with h5py.File(args.buffer, "r") as f:
        N_t = f["surface_psi"].shape[1]
        N_t_buffer = N_t
        pulse_polarisation = str(f.attrs.get("pulse_polarisation", "linear"))
        if pulse_polarisation == "elliptical":
            # NLM = (lmax+1)^2 for the multi-m elliptical buffer.
            import math as _math

            lmax = int(
                f.attrs.get("lmax", _math.isqrt(f["surface_psi"].shape[0]) - 1)
            )
        else:
            lmax = int(f.attrs.get("lmax", f["surface_psi"].shape[0] - 1))
        R_l = float(f.attrs.get("R_l", 100.0))
        buffer_m = f.attrs.get("m", None)
        buffer_m = None if buffer_m is None else int(buffer_m)
        if "surface_t" not in f:
            raise KeyError(
                "Dataset 'surface_t' missing from buffer. "
                "Re-run propagation with the updated SurfaceRecorder (Task 2.1)."
            )
        surface_t = f["surface_t"][:]  # (N_t,)

    # Elliptical buffers use the directional scheme-1 path.
    if pulse_polarisation == "elliptical":
        return _run_elliptical(args, parser, t0)

    # Resolve the fixed magnetic quantum number for the LINEAR path. The buffer
    # records the m it was propagated with; a stale/omitted --m must not silently
    # default to 0 and produce wrong coupling coefficients / Y_lm / angular nodes.
    if args.m is not None and buffer_m is not None and int(args.m) != buffer_m:
        raise ValueError(
            f"--m {int(args.m)} disagrees with the buffer's stored m={buffer_m} "
            f"({args.buffer}). Pass the matching --m (or omit it to adopt the "
            "buffer's m)."
        )
    m_eff = int(args.m) if args.m is not None else (buffer_m if buffer_m is not None else 0)

    if args.t_max is not None and args.cycles_max is not None:
        raise ValueError("Pass only one of --t-max or --cycles-max")
    if args.cycles_max is not None:
        config_path = _run_config_path()
        if config_path is None:
            raise FileNotFoundError("--cycles-max requires run_config.json next to surface buffer")
        config = json.loads(config_path.read_text())
        omega = float(config["omega0_au"])
        t_max = float(args.cycles_max) * (2.0 * np.pi / omega)
    else:
        t_max = args.t_max
    if t_max is not None:
        keep = int(np.searchsorted(surface_t, float(t_max), side="right"))
        if keep < 2:
            raise ValueError(f"time cutoff t_max={t_max} leaves only {keep} surface samples")
        N_t = min(keep, N_t)
        surface_t = surface_t[:N_t]
        log.info(f"Truncating t-SURFF integration to {N_t} samples, t <= {surface_t[-1]:.8g} a.u.")

    # Resolve A(t) — explicit file > auto-discover > field-free opt-in > error
    field_free_alpha = False
    if args.A_file is not None:
        A_t = np.load(args.A_file)
    elif (default_path := args.buffer.parent / "A_t.npy").exists():
        A_t = np.load(default_path)
        log.info(f"Using A(t) from {default_path}")
    elif args.field_free:
        A_t = np.zeros(N_t)
        field_free_alpha = True
        log.warning("--field-free: post-pass will run with A(t) ≡ 0")
    else:
        raise FileNotFoundError(
            "No A(t) file found. Pass --A-file <path>, place A_t.npy next to "
            "the surface buffer, or pass --field-free to opt into zero field."
        )

    A_t = _align_time_array(A_t, "A_t")
    A_t = A_t[:N_t]

    def _load_alpha_file(path: Path):
        alpha = _align_time_array(np.load(path), "alpha_t")
        alpha = alpha[:N_t]
        log.info(f"Using alpha(t) from {path}")
        return alpha

    # Prefer saved or analytic alpha(t); otherwise integrate sampled A(t).
    adjacent_alpha = args.buffer.parent / "alpha_t.npy"
    if field_free_alpha and args.alpha_file is None and args.alpha_mode != "file":
        alpha_t = np.zeros_like(A_t)
        log.warning("--field-free: using alpha(t) ≡ 0")
    elif args.alpha_mode == "file":
        if args.alpha_file is None:
            raise ValueError("--alpha-mode file requires --alpha-file <alpha_t.npy>")
        alpha_t = _load_alpha_file(args.alpha_file)
    elif args.alpha_mode == "analytic":
        if args.alpha_file is not None:
            log.info("--alpha-mode analytic ignores --alpha-file")
        alpha_t = _analytic_alpha_from_run_config()
    elif args.alpha_mode == "trapezoid":
        log.warning("Using explicit legacy trapezoid alpha(t) from sampled A(t)")
        alpha_t = alpha_of_t(A_t, surface_t)
    else:
        if args.alpha_file is not None:
            alpha_t = _load_alpha_file(args.alpha_file)
        elif adjacent_alpha.exists():
            alpha_t = _load_alpha_file(adjacent_alpha)
        else:
            try:
                alpha_t = _analytic_alpha_from_run_config()
            except (
                FileNotFoundError,
                KeyError,
                NotImplementedError,
                ValueError,
            ) as exc:
                log.warning(
                    "Falling back to legacy trapezoid alpha(t); analytic/file alpha "
                    f"was unavailable: {exc}"
                )
                alpha_t = alpha_of_t(A_t, surface_t)

    k_arr = (
        np.arange(args.k_N) * (args.k_max / float(args.k_N))
        if args.k_scheme == "qprop-scheme1"
        else np.linspace(args.k_min, args.k_max, args.k_N)
    )
    chunk_k = args.chunk_k if args.chunk_k is not None else 256

    b_direct = None
    theta_grid = None
    theta_w = None
    result = tsurff_amplitude_scheme1(
        buffer_path=args.buffer,
        A_t=A_t,
        alpha_t=alpha_t,
        surface_t=surface_t,
        R_l=R_l,
        k_arr=k_arr,
        lmax=lmax,
        m=m_eff,
        xp=cp,
        n_theta=args.n_theta,
        apply_half_hanning=args.apply_half_hanning,
        chunk_k=chunk_k,
        return_b_direct=args.pmd_from_b_direct,
        time_count=N_t,
        precision=args.postpass_precision,
        theta_batch=args.tsurff_theta_batch,
        return_theta_w=args.pmd_from_b_direct,
    )
    if args.pmd_from_b_direct:
        a_lm, b_direct, theta_grid, theta_w = result
    else:
        a_lm = result

    args.out_dir.mkdir(parents=True, exist_ok=True)
    np.save(args.out_dir / "tsurff_amplitude.npy", a_lm)

    k_cp = cp.asarray(k_arr)
    a_cp = cp.asarray(a_lm)
    E_arr, dP_dE = pes_from_amplitude(a_cp, k_cp)
    pes = np.stack([cp.asnumpy(E_arr), cp.asnumpy(dP_dE)], axis=1)
    np.save(args.out_dir / "pes_tsurff.npy", pes)

    # Save axes for PMD
    np.savez(
        args.out_dir / "pmd_axes.npz",
        k_arr=k_arr,
        E_arr=cp.asnumpy(E_arr),
        m=m_eff,
        apply_half_hanning=np.asarray(bool(args.apply_half_hanning)),
    )

    def _emit_timing(extra=None):
        payload = {
            "stage": "tsurff",
            "wall_time_s": _time.perf_counter() - t0,
            "polarisation": "linear",
            "expansion_scheme": 1,
            "lmax": int(lmax),
            "R_l": float(R_l),
            "m": m_eff,
            "k_min": float(args.k_min),
            "k_max": float(args.k_max),
            "k_N": int(args.k_N),
            "surface_samples": int(N_t),
            "precision": args.postpass_precision,
            "amplitude_shape": [int(n) for n in np.asarray(a_lm).shape],
        }
        # Effective node count after tsurff_amplitude_scheme1's internal
        # auto-scale (lmax/Volkov-bandwidth floor), not the requested
        # --n-theta: theta_grid.size is the ground truth when the
        # b-direct path ran it; otherwise fall back to the request.
        payload["n_theta"] = (
            int(theta_grid.size) if theta_grid is not None else int(args.n_theta)
        )
        if extra:
            payload.update(extra)
        write_timing(args.out_dir, payload)

    if args.pmd_from_b_direct:
        # Cone-free PMD straight from the directional amplitude b(k, theta).
        # pmd = sqrt(2E)|b|^2 on the scheme-1 n_theta quadrature grid. This
        # bypasses the a_l projection -> Y_{l,m} reconstruction (gpu-tdse-pmd),
        # so the angular-Nyquist cone at k >~ (lmax+1)/R_l is not re-imported.
        from gpu_tdse.postpass.pmd import pmd_from_b_direct

        b_cp = cp.asarray(b_direct)
        np.save(args.out_dir / "b_direct.npy", b_direct)
        pmd_b = pmd_from_b_direct(b_cp, k_cp)  # (N_k, n_theta)
        np.save(args.out_dir / "pmd.npy", cp.asnumpy(pmd_b))
        # Overwrite pmd_axes.npz with the theta grid included so the array is
        # drop-in for gpu-tdse-pmd-combine and PES integration over theta.
        # theta_w is the exact Gauss-Legendre quadrature weight per node
        # (2*pi*w_gl): sum(f * theta_w) over theta_arr reproduces the theta
        # integral exactly, so pes_from_pmd can skip the trapezoid
        # approximation instead of discarding these weights.
        np.savez(
            args.out_dir / "pmd_axes.npz",
            k_arr=k_arr,
            theta_arr=np.asarray(theta_grid),
            theta_w=np.asarray(theta_w),
            E_arr=cp.asnumpy(E_arr),
            m=m_eff,
            apply_half_hanning=np.asarray(bool(args.apply_half_hanning)),
        )
        _emit_timing(
            {"pmd_from_b_direct": True, "pmd_shape": [int(n) for n in pmd_b.shape]}
        )
        print(
            "t-SURFF done (cone-free b-direct PMD). "
            f"Amplitudes: {args.out_dir / 'tsurff_amplitude.npy'}; "
            f"PMD: {args.out_dir / 'pmd.npy'}"
        )
    else:
        _emit_timing()
        print(f"t-SURFF done. Amplitudes: {args.out_dir / 'tsurff_amplitude.npy'}")


def _run_elliptical(args, parser, t0):
    """Elliptical (xy-plane) t-SURFF scheme-1 path — directional b(k,theta,phi).

    Reads the multi-m elliptical surface buffer (``pulse_polarisation=
    'elliptical'``), builds the directional amplitude ``b(k, theta, phi)`` of
    shape ``(N_k, N_theta, N_phi)`` via
    :func:`gpu_tdse.postpass.tsurff.tsurff_amplitude_elliptical_scheme1`, and
    writes it to ``tsurff_amplitude.npy`` (NOT a ``(N_k, NLM)`` collapse).
    Uses the STORED ``alpha_x_t`` / ``alpha_y_t`` (no re-integration of A).
    """
    import time as _time

    import cupy as cp
    import h5py
    from gpu_tdse.cli.common import elliptical_theta_grid
    from gpu_tdse.io import write_timing
    from gpu_tdse.postpass.tsurff import tsurff_amplitude_elliptical_scheme1

    if args.pmd_from_b_direct:
        log.info(
            "--pmd-from-b-direct is implicit for the elliptical path: "
            "tsurff_amplitude.npy IS the directional b(k, theta, phi)."
        )

    with h5py.File(args.buffer, "r") as f:
        surface_t = np.asarray(f["surface_t"][:], dtype=np.float64)
        N_t = surface_t.size
        lmax = int(f.attrs.get("lmax", 0))
        R_l = float(f.attrs.get("R_l", 100.0))
        A_x_t = np.asarray(f["A_x_t"][:], dtype=np.float64)
        A_y_t = np.asarray(f["A_y_t"][:], dtype=np.float64)
        alpha_x_t = np.asarray(f["alpha_x_t"][:], dtype=np.float64)
        alpha_y_t = np.asarray(f["alpha_y_t"][:], dtype=np.float64)

    # Optional time truncation (mirrors the linear path).
    if args.t_max is not None and args.cycles_max is not None:
        raise ValueError("Pass only one of --t-max or --cycles-max")
    t_max = args.t_max
    if args.cycles_max is not None:
        cfg_path = args.buffer.parent / "run_config.json"
        if not cfg_path.exists():
            raise FileNotFoundError(
                "--cycles-max requires run_config.json next to surface buffer"
            )
        cfg = json.loads(cfg_path.read_text())
        omega = float(cfg["omega0_au"])
        t_max = float(args.cycles_max) * (2.0 * np.pi / omega)
    time_count = None
    if t_max is not None:
        keep = int(np.searchsorted(surface_t, float(t_max), side="right"))
        if keep < 2:
            raise ValueError(
                f"time cutoff t_max={t_max} leaves only {keep} surface samples"
            )
        time_count = min(keep, N_t)
        log.info(
            "Truncating elliptical t-SURFF integration to %d samples, "
            "t <= %.8g a.u.",
            time_count,
            surface_t[time_count - 1],
        )

    k_arr = (
        np.arange(args.k_N) * (args.k_max / float(args.k_N))
        if args.k_scheme == "qprop-scheme1"
        else np.linspace(args.k_min, args.k_max, args.k_N)
    )
    theta_grid = elliptical_theta_grid(args.theta_N)
    phi_grid = np.linspace(
        0.0, 2.0 * np.pi, int(args.phi_N),
        endpoint=args.phi_scheme == "endpoint-inclusive",
    )
    chunk_k = args.chunk_k if args.chunk_k is not None else 256

    b = tsurff_amplitude_elliptical_scheme1(
        buffer_path=args.buffer,
        pulse=None,
        k_grid=k_arr,
        theta_grid=theta_grid,
        phi_grid=phi_grid,
        lmax=lmax,
        alpha_x_t=alpha_x_t,
        alpha_y_t=alpha_y_t,
        A_x_t=A_x_t,
        A_y_t=A_y_t,
        surface_t=surface_t,
        R_l=R_l,
        xp=cp,
        apply_half_hanning=args.apply_half_hanning,
        chunk_k=chunk_k,
        chunk_t=args.chunk_t,
        time_count=time_count,
        precision=args.postpass_precision,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    # Directional b(k, theta, phi), shape (N_k, N_theta, N_phi), complex128.
    np.save(args.out_dir / "tsurff_amplitude.npy", b)
    np.savez(
        args.out_dir / "pmd_axes.npz",
        k_arr=k_arr,
        theta_arr=theta_grid,
        phi_arr=phi_grid,
        E_arr=k_arr ** 2 / 2.0,
        apply_half_hanning=np.asarray(bool(args.apply_half_hanning)),
    )
    write_timing(
        args.out_dir,
        {
            "stage": "tsurff",
            "wall_time_s": _time.perf_counter() - t0,
            "polarisation": "elliptical",
            "expansion_scheme": 1,
            "lmax": int(lmax),
            "R_l": float(R_l),
            "k_min": float(args.k_min),
            "k_max": float(args.k_max),
            "k_N": int(args.k_N),
            "theta_N": int(args.theta_N),
            "phi_N": int(args.phi_N),
            "surface_samples": int(time_count if time_count is not None else N_t),
            "precision": args.postpass_precision,
            "amplitude_shape": [int(n) for n in b.shape],
        },
    )
    print(
        "t-SURFF done (elliptical, directional b(k,theta,phi)). "
        f"Amplitude: {args.out_dir / 'tsurff_amplitude.npy'} "
        f"shape={b.shape}"
    )


if __name__ == "__main__":
    main()
