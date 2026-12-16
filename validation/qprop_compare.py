"""Compare HASTA and Qprop spectra on the Qprop sampling grid."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator


def assert_finite(values, label: str) -> None:
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{label}: non-finite values")


def _axis(values, label: str) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    assert_finite(values, label)
    if values.ndim != 1 or values.size < 2 or np.any(np.diff(values) <= 0):
        raise ValueError(f"{label}: expected a strictly increasing axis with at least two points")
    return values


def _metrics(gpu, ref) -> dict:
    assert_finite(gpu, "HASTA spectrum")
    assert_finite(ref, "Qprop spectrum")
    nr = np.linalg.norm(ref.ravel())
    ng = np.linalg.norm(gpu.ravel())
    if nr == 0:
        raise ValueError("Qprop reference has zero norm over the comparison domain")
    return dict(
        rel_l2=float(np.linalg.norm((gpu - ref).ravel()) / nr),
        rel_l2_shape=float(np.linalg.norm(((gpu / ng if ng else gpu) - ref / nr).ravel())),
        max_rel_error=float(np.max(np.abs(gpu - ref)) / np.max(np.abs(ref))),
        n_points=int(ref.size),
    )


def load_reference(references_dir: Path, case: str) -> dict:
    with np.load(references_dir / case / "reference.npz", allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    for key, value in arrays.items():
        assert_finite(value, f"Qprop {case}/{key}")
    return arrays


def find_artifact(run_dir: Path, name: str, explicit: str | None = None) -> Path:
    run_dir = Path(run_dir)
    if explicit:
        path = Path(explicit)
        path = path if path.is_absolute() else run_dir / path
        if not path.is_file():
            raise FileNotFoundError(path)
        return path
    matches = sorted(run_dir.rglob(name))
    if len(matches) > 1:
        corrected = [p for p in matches if "pmd_isurfv" in p.parts]
        if len(corrected) == 1:
            return corrected[0]
    if len(matches) != 1:
        raise ValueError(f"Expected one {name} under {run_dir}, found {len(matches)}; use --gpu-file")
    return matches[0]


def load_gpu_pmd(run_dir: Path, explicit: str | None = None, angle: str = "phi"):
    path = find_artifact(run_dir, "pmd.npy", explicit)
    z = np.asarray(np.load(path, allow_pickle=False), dtype=float)
    if angle == "phi" and z.ndim == 3 and z.shape[1] == 1:
        z = z[:, 0, :]
    with np.load(path.with_name("pmd_axes.npz"), allow_pickle=False) as axes:
        k = np.asarray(axes["k_arr"] if "k_arr" in axes else axes["k"], dtype=float)
        a = np.asarray(axes[f"{angle}_arr"] if f"{angle}_arr" in axes else axes[angle], dtype=float)
    if z.shape != (k.size, a.size):
        raise ValueError(f"{path}: PMD shape {z.shape} does not match its axes")
    return z, k, a, path


def hhg_spectrum_from_timeseries(T, d2s1, d2s2=None, ncut=201):
    """Apply the Qprop plot_hhg.py window and FFT to either acceleration record."""
    T = _axis(T, "HHG times")
    if T.size <= 2 * ncut + 1:
        raise ValueError("HHG record is too short for the Qprop window")
    if not np.allclose(np.diff(T), T[1] - T[0], rtol=1e-6, atol=1e-10):
        raise ValueError("HHG reference times must be uniformly spaced")
    dt = T[1] - T[0]
    domega = np.pi / T[-1]
    nomega = int((np.pi / dt) / domega) + 1
    win = np.zeros_like(T)
    tw = (T[ncut:-ncut - 1] - T[ncut]) / T[-2 * ncut - 1]
    win[ncut:-ncut - 1] = np.sin(np.pi * tw) ** 2
    power = np.zeros(nomega)
    for accel in (d2s1, d2s2):
        if accel is None:
            continue
        accel = np.asarray(accel, dtype=float)
        assert_finite(accel, "HHG acceleration")
        if accel.shape != T.shape:
            raise ValueError("HHG acceleration and time shapes differ")
        power += np.abs(np.fft.rfft(accel * win, n=2 * nomega - 1)) ** 2
    return np.arange(nomega) * domega, power


def qprop_hhg_ref(ref: dict, ncut: int = 201) -> dict:
    omega, power = hhg_spectrum_from_timeseries(ref["T"], ref["d2s1"], ref["d2s2"], ncut)
    return dict(x=omega, y=power, T=ref["T"], ncut=ncut)


def load_gpu_hhg(run_dir: Path, ref_T: np.ndarray, ref_ncut: int, explicit: str | None = None):
    path = find_artifact(run_dir, "hhg_record.npz", explicit)
    with np.load(path, allow_pickle=False) as data:
        tg = _axis(data["t_au"], "HASTA HHG times")
        ag = np.asarray(data["accel"], dtype=float)
    assert_finite(ag, "HASTA HHG acceleration")
    if ag.shape != tg.shape:
        raise ValueError("HASTA HHG acceleration and time shapes differ")
    if ref_T[0] < tg[0] - 1e-9 or ref_T[-1] > tg[-1] + 1e-9:
        raise ValueError("HASTA HHG record does not cover the Qprop time interval")
    omega, power = hhg_spectrum_from_timeseries(ref_T, np.interp(ref_T, tg, ag), ncut=ref_ncut)
    return omega, power, path, "Acceleration resampled onto Qprop times; identical window and FFT"


def compare_curve(ref_x, ref_y, gpu_x, gpu_y, log: bool = False) -> dict:
    xq, xg = _axis(ref_x, "Qprop frequency"), _axis(gpu_x, "HASTA frequency")
    r, g = np.asarray(ref_y, float), np.asarray(gpu_y, float)
    assert_finite(r, "Qprop spectrum")
    assert_finite(g, "HASTA spectrum")
    if r.shape != xq.shape or g.shape != xg.shape:
        raise ValueError("Spectrum and frequency shapes differ")
    mask = (xq >= xg[0]) & (xq <= xg[-1])
    if not mask.any():
        raise ValueError("HASTA and Qprop frequency ranges do not overlap")
    full = np.interp(xq, xg, g, left=np.nan, right=np.nan)
    result = _metrics(full[mask], r[mask])
    result.update(
        domain=[float(xq[mask][0]), float(xq[mask][-1])],
        ref_domain=[float(xq[0]), float(xq[-1])], coverage=float(mask.mean()),
        interpolated=not np.array_equal(xq, xg), gpu_interp_full=full,
        ref_x=xq, ref_y=r,
    )
    if log:
        floor = max(float(r[mask].max()), float(full[mask].max())) * 1e-12
        lm = _metrics(np.log10(np.clip(full[mask], floor, None)), np.log10(np.clip(r[mask], floor, None)))
        result["rel_l2_log10"] = lm["rel_l2"]
    return result


def compare_map(ref_k, ref_angle, ref_z, gpu_z, gpu_k, gpu_angle, periodic: bool = True) -> dict:
    kq, aq = _axis(ref_k, "Qprop k"), _axis(ref_angle, "Qprop angle")
    kg, ag = _axis(gpu_k, "HASTA k"), _axis(gpu_angle, "HASTA angle")
    zq, zg = np.asarray(ref_z, float), np.asarray(gpu_z, float)
    if zq.shape != (kq.size, aq.size) or zg.shape != (kg.size, ag.size):
        raise ValueError("PMD shape does not match its axes")
    assert_finite(zq, "Qprop PMD")
    assert_finite(zg, "HASTA PMD")
    same = np.array_equal(kq, kg) and np.array_equal(aq, ag)
    if same:
        full = zg
    else:
        target_angle = aq
        if periodic:
            span = ag[-1] - ag[0]
            if span > 2 * np.pi + 1e-6:
                raise ValueError("Azimuth spans more than one period")
            if np.isclose(span, 2 * np.pi, rtol=0, atol=1e-6):
                ag, zg = ag[:-1], zg[:, :-1]
            ag = np.append(ag, ag[0] + 2 * np.pi)
            zg = np.concatenate((zg, zg[:, :1]), axis=1)
            target_angle = (aq - ag[0]) % (2 * np.pi) + ag[0]
        interpolator = RegularGridInterpolator((kg, ag), zg, bounds_error=False, fill_value=np.nan)
        kk, aa = np.meshgrid(kq, target_angle, indexing="ij")
        full = interpolator(np.stack((kk, aa), axis=-1))
    mask = np.isfinite(full)
    if not mask.any():
        raise ValueError("HASTA and Qprop PMD grids do not overlap")
    result = _metrics(full[mask], zq[mask])
    included_k = kq[np.any(mask, axis=1)]
    result.update(
        domain=[float(included_k[0]), float(included_k[-1])],
        ref_domain=[float(kq[0]), float(kq[-1])], coverage=float(mask.mean()),
        interpolated=not same, gpu_interp_full=full,
        ref_k=kq, ref_phi=aq, ref_z=zq,
    )
    return result
