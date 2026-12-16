"""Write hhg_spectrum.npz from scalar or vector acceleration records.

Scalar spectra use infinite-time truncation; vector spectra use a shared
full-record FFT, preserving component phases.
"""

from __future__ import annotations

import argparse
import json
import logging
import warnings
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
_TWO_PI = 2.0 * np.pi


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _load_run_config(run_dir: Path) -> dict:
    """Load run_config.json; return {} if absent."""
    cfg_path = run_dir / "run_config.json"
    if cfg_path.exists():
        with cfg_path.open() as fh:
            return json.load(fh)
    log.warning(
        "run_config.json not found in %s; will use metadata from hhg_record.npz.",
        run_dir,
    )
    return {}


def _omega0_from_config(cfg: dict) -> float | None:
    """Extract omega0_au from run_config keys (wavelength_nm or omega0_au)."""
    if "omega0_au" in cfg:
        return float(cfg["omega0_au"])
    if "wavelength_nm" in cfg:
        lam_nm = float(cfg["wavelength_nm"])
        # omega_au = 2*pi * c_au / lambda_au,  c_au = 137.036
        # lambda_au = lambda_nm * 1e-9 / 5.2918e-11 = lambda_nm * 18.8973
        lam_au = lam_nm * 18.8973
        return _TWO_PI * 137.036 / lam_au
    return None


def _T_pulse_from_config(cfg: dict, omega0_au: float) -> float | None:
    """Return pulse_end_au, or estimate the primary pulse end from its cycles.

    The estimate excludes any second-pulse tail.
    """
    pulse_end = cfg.get("pulse_end_au")
    if pulse_end is not None:
        return float(pulse_end)

    cycles = cfg.get("Ndur") or cfg.get("cycles") or cfg.get("ncycles")
    if cycles is None:
        return None
    T_L = _TWO_PI / omega0_au
    T_pulse = float(cycles) * T_L
    laser_start_TL = cfg.get("laser_start_TL") or 0.0
    T_pulse = T_pulse + float(laser_start_TL) * T_L
    if cfg.get("laser2") is not None:
        warnings.warn(
            "run_config.json has a second pulse but no pulse_end_au (legacy run); "
            "T_pulse may end before the second pulse does, biasing the HHG t_f. "
            "Re-run propagation to record pulse_end_au.",
            UserWarning,
            stacklevel=2,
        )
    return T_pulse


def _apply_window(accel: np.ndarray, window: str) -> np.ndarray:
    """Apply optional spectral window to acceleration array."""
    n = len(accel)
    if window == "none":
        return accel
    if window == "hann":
        w = np.hanning(n)
    elif window == "blackman-harris":
        # Standard 4-term Blackman-Harris
        k = np.arange(n) / (n - 1)
        w = (
            0.35875
            - 0.48829 * np.cos(_TWO_PI * k)
            + 0.14128 * np.cos(2 * _TWO_PI * k)
            - 0.01168 * np.cos(3 * _TWO_PI * k)
        )
    else:
        raise ValueError(f"Unknown window: {window!r}")
    return accel * w


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------



def _run_vector_spectrum(run_dir: Path, window: str, time_range: str) -> Path:
    """Transform all components on one time interval, preserving relative phase."""
    if time_range == "infinite-time":
        raise ValueError(
            "Vector HHG has no general simultaneous velocity zero crossing; "
            "use --time-range full (default for vector records) or pulse."
        )
    if time_range not in {"full", "pulse"}:
        raise ValueError(f"Unknown --time-range: {time_range!r}")
    with np.load(run_dir / "hhg_record_elliptical.npz") as rec:
        t = np.asarray(rec["t_au"], dtype=np.float64)
        if (t.ndim != 1 or t.size < 2 or not np.all(np.isfinite(t))
                or np.any(np.diff(t) <= 0)):
            raise ValueError("Vector HHG needs at least two increasing finite times")
        dt = float(t[1] - t[0])
        if not np.allclose(np.diff(t), dt, rtol=1e-7, atol=1e-12):
            raise ValueError("Vector HHG FFT requires uniformly spaced times")
        cfg = _load_run_config(run_dir)
        omega0 = _omega0_from_config(cfg)
        if omega0 is None:
            omega0 = float(rec.get("omega0_au", np.nan))
        pulse_end = cfg.get("pulse_end_au")
        if pulse_end is None and np.isfinite(omega0) and omega0 > 0:
            pulse_end = _T_pulse_from_config(cfg, omega0)
        if time_range == "pulse" and pulse_end is None:
            raise ValueError("--time-range pulse requires pulse end metadata")
        omega = _TWO_PI * np.fft.fftfreq(t.size, d=dt)
        positive = omega >= 0
        omega = omega[positive]
        output = dict(
            omega_au=omega,
            harmonic_order=omega / omega0 if np.isfinite(omega0) and omega0 > 0
                else np.full_like(omega, np.nan),
            T_pulse=np.array(pulse_end if pulse_end is not None else np.nan),
            t_f=np.array(min(float(t[-1]), float(pulse_end))
                if time_range == "pulse" else float(t[-1])),
            time_range=np.array(time_range), window=np.array(window),
        )
        for axis in "xyz":
            key = f"accel_{axis}"
            values = np.asarray(rec[key], dtype=np.float64) if key in rec else (
                np.zeros_like(t) if axis == "z" else None)
            if values is None or values.shape != t.shape or not np.all(np.isfinite(values)):
                raise ValueError(f"{key} must contain one finite value per time")
            values = values.copy()
            if time_range == "pulse":
                values[t > pulse_end] = 0
            amplitude = (np.fft.fft(_apply_window(values, window)) * dt)[positive]
            output[f"amplitude_{axis}"] = amplitude
            output[f"S_{axis}"] = np.abs(amplitude) ** 2
        output["S"] = output["S_x"] + output["S_y"] + output["S_z"]
        # Plus/minus denote (x ± iy)/sqrt(2), not observer-dependent handedness.
        for label, sign in (("plus", 1), ("minus", -1)):
            amplitude = (output["amplitude_x"] + sign * 1j * output["amplitude_y"]) / np.sqrt(2)
            output[f"amplitude_{label}"] = amplitude
            output[f"S_{label}"] = np.abs(amplitude) ** 2
    out_path = run_dir / "hhg_spectrum.npz"
    np.savez(out_path, **output)
    return out_path


def run_hhg_spectrum(
    run_dir: Path,
    window: str = "none",
    time_range: str = "auto",
) -> Path:
    """Compute and save HHG spectrum.  Returns path to hhg_spectrum.npz."""
    run_dir = Path(run_dir)
    npz_path = run_dir / "hhg_record.npz"
    vector_path = run_dir / "hhg_record_elliptical.npz"
    if npz_path.exists() and vector_path.exists():
        raise ValueError("Both scalar and vector HHG records exist; use an unambiguous run directory")
    if vector_path.exists():
        return _run_vector_spectrum(run_dir, window, "full" if time_range == "auto" else time_range)
    if time_range == "auto":
        time_range = "infinite-time"
    if not npz_path.exists():
        raise FileNotFoundError(f"hhg_record.npz not found in {run_dir}")

    rec = np.load(npz_path)

    # ---- Time / acceleration arrays ----------------------------------------
    t_au = rec["t_au"].astype(np.float64)
    accel = rec["accel"].astype(np.float64)
    dipole = rec.get("dipole", np.array([], dtype=np.float64))
    # dipole may be an array; convert to scalar for diagnostics
    if hasattr(dipole, "__len__") and len(dipole) > 0:
        dipole_at_t0 = float(dipole[0])
    else:
        dipole_at_t0 = float("nan")

    dt_au = float(rec["dt_au"]) if "dt_au" in rec.files else float(t_au[1] - t_au[0])

    # ---- Metadata: prefer run_config, fallback to npz ----------------------
    cfg = _load_run_config(run_dir)

    # omega0
    omega0_au: float = float("nan")
    cfg_omega = _omega0_from_config(cfg)
    if cfg_omega is not None:
        omega0_au = cfg_omega
    elif "omega0_au" in rec.files:
        v = float(rec["omega0_au"])
        if np.isfinite(v):
            omega0_au = v

    # T_pulse
    T_pulse: float | None = None
    if np.isfinite(omega0_au) and cfg:
        T_pulse = _T_pulse_from_config(cfg, omega0_au)
    if T_pulse is None:
        # Last resort: use full record duration
        T_pulse = float(t_au[-1])
        log.warning(
            "Could not determine T_pulse from config; using t[-1]=%.4f a.u.", T_pulse
        )

    # cutoff from npz if stored
    cutoff_omega_au = float("nan")
    if "cutoff_omega_au" in rec.files:
        v = float(rec["cutoff_omega_au"])
        if np.isfinite(v):
            cutoff_omega_au = v

    # find_t_f needs the dipole velocity <z_dot> (Bandrauk 2009 Eq. 2.22/2.23);
    # reconstruct a missing/empty velocity_fd as the antiderivative of the
    # acceleration (Bauer 2017 Eq. 99) with v(t0)=0, not np.gradient(accel)
    # (that would be the jerk, a different quantity).
    velocity_fd = (
        rec["velocity_fd"].astype(np.float64)
        if "velocity_fd" in rec.files
        else np.array([], dtype=np.float64)
    )
    if velocity_fd.size != accel.size:
        log.warning(
            "velocity_fd absent/empty/mismatched in hhg_record.npz; "
            "reconstructing velocity as the cumulative-trapezoid antiderivative "
            "of the acceleration (Bauer Eq. 99), not gradient(accel) (= jerk)."
        )
        _dv = 0.5 * (accel[1:] + accel[:-1]) * np.diff(t_au)
        velocity_fd = np.concatenate([[0.0], np.cumsum(_dv)])

    # ---- t_f: infinite-time truncation boundary ----------------------------
    from gpu_tdse.postpass._hhg_helpers import find_t_f

    t_f = find_t_f(t_au, velocity_fd, T_pulse)
    log.info("t_f = %.4f a.u.  (T_pulse = %.4f a.u.)", t_f, T_pulse)

    # ---- Boundary diagnostics ----------------------------------------------
    velocity_fd_at_tf = float(np.interp(t_f, t_au, velocity_fd))
    velocity_fd_at_t0 = float(velocity_fd[0])

    if abs(velocity_fd_at_tf) > 1e-3:
        warnings.warn(
            f"|velocity_fd(t_f)| = {abs(velocity_fd_at_tf):.3e} > 1e-3; "
            "pulse may not be fully terminated at t_f.  "
            "The HHG spectrum may have boundary artefacts.",
            UserWarning,
            stacklevel=2,
        )
    if abs(velocity_fd_at_t0) > 1e-6:
        warnings.warn(
            f"|velocity_fd(t=0)| = {abs(velocity_fd_at_t0):.3e} > 1e-6; "
            "non-zero initial velocity — check that pulse ramp-on is correct.",
            UserWarning,
            stacklevel=2,
        )
    if np.isfinite(dipole_at_t0) and abs(dipole_at_t0) > 1e-6:
        warnings.warn(
            f"|dipole(t=0)| = {abs(dipole_at_t0):.3e} > 1e-6; "
            "non-zero initial dipole — check initial state.",
            UserWarning,
            stacklevel=2,
        )

    # ---- Build acceleration according to --time-range ----------------------
    if time_range == "infinite-time":
        accel_use = accel.copy()
        accel_use[t_au > t_f] = 0.0
    elif time_range == "pulse":
        accel_use = accel.copy()
        accel_use[t_au > T_pulse] = 0.0
    elif time_range == "full":
        accel_use = accel.copy()
    else:
        raise ValueError(f"Unknown --time-range: {time_range!r}")

    # ---- Optional window ---------------------------------------------------
    accel_use = _apply_window(accel_use, window)

    # ---- FFT (plain trapezoidal: no extra normalisation) -------------------
    N = len(accel_use)
    fft_raw = np.fft.fft(accel_use) * dt_au  # Eq. analogous to Bauer Ch. 2 §IV
    S = np.abs(fft_raw) ** 2

    # Positive-frequency half
    omega_au = _TWO_PI * np.fft.fftfreq(N, d=dt_au)
    pos_mask = omega_au >= 0.0
    omega_au = omega_au[pos_mask]
    S = S[pos_mask]

    # Harmonic order axis
    if np.isfinite(omega0_au) and omega0_au > 0.0:
        harmonic_order = omega_au / omega0_au
    else:
        harmonic_order = np.full_like(omega_au, float("nan"))

    # ---- Save output -------------------------------------------------------
    out_path = run_dir / "hhg_spectrum.npz"
    np.savez(
        out_path,
        omega_au=omega_au,
        S=S,
        harmonic_order=harmonic_order,
        t_f=np.array(t_f),
        T_pulse=np.array(T_pulse),
        cutoff_omega_au=np.array(cutoff_omega_au),
        boundary_diagnostics_velocity_at_tf=np.array(velocity_fd_at_tf),
        boundary_diagnostics_velocity_at_t0=np.array(velocity_fd_at_t0),
        boundary_diagnostics_dipole_at_t0=np.array(dipole_at_t0),
    )
    log.info("Wrote %s", out_path)
    return out_path


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gpu-tdse-hhg",
        description=(
            "Compute scalar or vector HHG spectra from a run directory. "
            "Vector records use a shared interval for all components."
        ),
    )
    parser.add_argument(
        "run_dir",
        type=Path,
        help="Run directory containing hhg_record.npz or hhg_record_elliptical.npz.",
    )
    parser.add_argument(
        "--window",
        choices=["none", "hann", "blackman-harris"],
        default="none",
        help=(
            "Spectral window applied identically to every component before FFT "
            "(default: none).  "
            "Vector records use a shared interval for all components."
        ),
    )
    parser.add_argument(
        "--time-range",
        choices=["auto", "infinite-time", "pulse", "full"],
        default="auto",
        help=(
            "Time range for the FFT (default: auto: scalar infinite-time, vector full).  "
            "'infinite-time' is scalar-only and zeros acceleration after t_f. "
            "'pulse' zeros after T_pulse.  "
            "'full' uses the entire record.  "
            "Vector records use a shared interval for all components."
        ),
    )
    return parser


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    args = build_parser().parse_args(argv)

    import warnings

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out_path = run_hhg_spectrum(
            run_dir=args.run_dir,
            window=args.window,
            time_range=args.time_range,
        )
    for w in caught:
        print(f"WARNING: {w.message}")

    print(f"HHG spectrum written to {out_path}")


if __name__ == "__main__":
    main()
