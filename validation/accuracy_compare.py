"""Accuracy diagnostics: HASTA truncated-potential t-SURFF/i-SURFV vs full-Coulomb i-SURFC.

This is NOT the Qprop benchmark comparator (``qprop_compare.py``). Qprop
validation matches HASTA against Qprop on an identical truncated Hamiltonian
and workload. This module instead compares three HASTA extraction methods
run on the SAME laser but on two DIFFERENT Hamiltonians (a surface run with
the potential truncated inside the extraction radius, and a Coulomb run with
an untruncated tail extracted with i-SURFC):

  * bare t-SURFF, evaluated at the end of the pulse (tau_p), before any
    asymptotic correction -- known to strongly underestimate low-k yield;
  * t-SURFF + i-SURFV, the corrected surface-flux spectrum;
  * i-SURFC, the Coulomb-target (field-free Coulomb scattering) surface-flux
    spectrum on the untruncated tail.

Because the Hamiltonians differ by construction, the numbers produced here
are descriptive method/geometry differences, never a matched-Hamiltonian
accuracy verdict, and the i-SURFC side is not assumed converged (see its
``provenance.json`` ``reference_status`` when present). Grid points are
loaded from explicit, named stage paths only -- never a recursive filename
search -- because more than one candidate artifact can legitimately exist
under the same run directory (e.g. both ``pmd_isurfv/pmd.npy`` and
``isurfv/pmd_isurfv.npy`` naming conventions have been used).
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_VALIDATION_DIR = Path(__file__).resolve().parent
if str(_VALIDATION_DIR) not in sys.path:
    sys.path.insert(0, str(_VALIDATION_DIR))
import qprop_compare as qc  # noqa: E402

# Effective-laser fields that gate a hard "same laser" requirement. Deliberately
# excludes the top-level ``wavelength_nm``/``intensity_Wcm2`` convenience fields:
# this solver's run_config records those as nominal single-colour values, while
# the actual propagated field is the composite two-pulse field fully described by
# omega0_au/E0_au plus the laser2_* fields and the shared envelope/delay/polarisation
# settings below. Comparing the nominal fields would pass laser pairs whose real
# fields differ, or fail pairs whose real fields match.
LASER_KEYS = (
    "omega0_au", "E0_au", "ellipticity", "helicity", "delay", "envelope",
    "Ndur", "cep", "pulse_window", "laser2", "laser2_envelope", "laser2_ellipticity",
    "laser2_helicity", "laser2_angle_deg", "laser_start_TL",
    "ramp_cycles", "laser2_ramp_cycles",
)
INFORMATIONAL_LASER_KEYS = ("wavelength_nm", "intensity_Wcm2")
TARGET_KEYS = ("atom", "initial_state", "m")
HAMILTONIAN_KEYS = ("cutoff_Rco", "cutoff_smoothing")
NUMERICS_KEYS = (
    "dt", "lmax", "rmax", "Nr", "bicgstab_tol", "propagation_precision",
    "R_im", "W_im", "V_im_max",
)

# Production/reference HEADLINE comparisons (the primary reported number, as
# opposed to the unrestricted "raw" full-spectrum metric or the separate
# "low_k" diagnostic band) are computed strictly above this momentum. k=0.1
# itself is excluded (mask is k > HEADLINE_K_MIN_AU, not k >=). This is a
# fixed physical cutoff, independent of any case's own low_k_max diagnostic
# threshold in campaign.toml.
HEADLINE_K_MIN_AU = 0.1


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _native(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {k: _native(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_native(v) for v in value]
    return value


def _close(a, b) -> bool:
    if a is None or b is None:
        return a is b
    if isinstance(a, (list, tuple)) or isinstance(b, (list, tuple)):
        a, b = list(a), list(b)
        return len(a) == len(b) and all(_close(x, y) for x, y in zip(a, b))
    if isinstance(a, str) or isinstance(b, str):
        return a == b
    try:
        return math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-12)
    except (TypeError, ValueError):
        return a == b


# ─── Stage loading: explicit named paths only, never a recursive search ─────

@dataclass
class Stage:
    name: str
    pmd: np.ndarray          # (N_k, N_theta, N_phi), dP/(dE dOmega) = k|amplitude|^2
    k: np.ndarray
    theta: np.ndarray
    phi: np.ndarray
    data_path: Path
    axes_path: Path
    kind: str                 # provenance note: how pmd was obtained


def _load_axes(axes_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not axes_path.is_file():
        raise FileNotFoundError(f"missing axes file: {axes_path}")
    with np.load(axes_path, allow_pickle=False) as ax:
        k = np.asarray(ax["k_arr"], dtype=float)
        theta = np.asarray(ax["theta_arr"], dtype=float)
        # Linear-polarization CLI stages (e.g. the "pmd"/"tsurff" longwave/hhg
        # layout) write a 2-D (k, theta) axes file with no phi_arr at all: the
        # observable genuinely has no phi dependence for an axisymmetric
        # fixed-m run. Synthesize the same single-point phi=[0.0] convention
        # already used by _load_linear_isurfc_reconstruction below, rather
        # than raising -- this is a normalization of a real degenerate axis,
        # not fabricated data.
        phi = np.asarray(ax["phi_arr"], dtype=float) if "phi_arr" in ax else np.array([0.0])
    return k, theta, phi


def _check_pmd(pmd: np.ndarray, k: np.ndarray, theta: np.ndarray, phi: np.ndarray, label: str) -> None:
    if pmd.ndim != 3 or pmd.shape != (k.size, theta.size, phi.size):
        raise ValueError(f"{label}: PMD shape {pmd.shape} does not match its axes "
                          f"(k={k.size}, theta={theta.size}, phi={phi.size})")
    qc.assert_finite(pmd, label)
    floor = -1e-8 * max(float(np.max(pmd)), 1e-300)
    if np.any(pmd < floor):
        raise ValueError(f"{label}: PMD has values below numerical noise floor (min={pmd.min():.3e})")


def _load_direct_pmd(pmd_path: Path, name: str, kind: str) -> Stage:
    axes_path = pmd_path.with_name("pmd_axes.npz")
    k, theta, phi = _load_axes(axes_path)
    pmd = np.asarray(np.load(pmd_path, allow_pickle=False), dtype=float)
    if pmd.ndim == 2 and pmd.shape == (k.size, theta.size) and phi.size == 1:
        # Same no-phi linear layout as above: the saved array omits the
        # degenerate trailing phi axis entirely. Add it back as a pure
        # reshape (view), not a computed or invented value.
        pmd = pmd[:, :, None]
        kind = kind + "; 2-D (k,theta) array with no saved phi axis, reshaped to (k,theta,1)"
    _check_pmd(pmd, k, theta, phi, f"{name} ({pmd_path})")
    return Stage(name=name, pmd=pmd, k=k, theta=theta, phi=phi,
                 data_path=pmd_path, axes_path=axes_path, kind=kind)


def _load_amplitude_pmd(amp_path: Path, name: str, kind: str) -> Stage:
    axes_path = amp_path.with_name("pmd_axes.npz")
    k, theta, phi = _load_axes(axes_path)
    amp = np.load(amp_path, allow_pickle=False)
    if amp.ndim != 3:
        raise ValueError(f"{name} ({amp_path}): expected a directional 3-D amplitude "
                          f"(N_k, N_theta, N_phi), got shape {amp.shape}")
    qc.assert_finite(amp, f"{name} amplitude ({amp_path})")
    pmd = k[:, None, None] * np.abs(amp) ** 2
    _check_pmd(pmd, k, theta, phi, f"{name} ({amp_path})")
    return Stage(name=name, pmd=pmd, k=k, theta=theta, phi=phi,
                 data_path=amp_path, axes_path=axes_path, kind=kind)


def _read_fixed_m(run_dir: Path) -> int:
    cfg_path = run_dir / "propagation" / "run_config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"cannot determine fixed m for linear i-SURFC reconstruction: "
                                 f"missing {cfg_path}")
    cfg = json.loads(cfg_path.read_text())
    if "m" not in cfg:
        raise KeyError(f"{cfg_path}: no 'm' field; cannot fix the reconstruction magnetic quantum number")
    return int(cfg["m"])


def _sph_harm_y(l: int, m: int, theta: np.ndarray, phi: float) -> np.ndarray:
    try:
        from scipy.special import sph_harm_y
        return sph_harm_y(l, m, theta, phi)
    except ImportError:  # scipy < 1.15
        from scipy.special import sph_harm as _sh
        return _sh(m, l, phi, theta)


def _load_linear_reconstruction(amp_path: Path, run_dir: Path, axes_path: Path, name: str) -> Stage:
    """Reconstruct fixed-m partial waves on the angular grid saved by this run."""
    k, theta, _phi_unused = _load_axes(axes_path)
    with np.load(amp_path.with_name("pmd_axes.npz"), allow_pickle=False) as axes:
        if not np.array_equal(k, axes["k_arr"]):
            raise ValueError(f"{amp_path}: reconstruction and amplitude k axes differ")
    amp = np.load(amp_path, allow_pickle=False)
    if amp.ndim != 2:
        raise ValueError(f"{amp_path}: expected a fixed-m (N_k, lmax+1) "
                          f"array, got shape {amp.shape}")
    if amp.shape[0] != k.size:
        raise ValueError(f"{amp_path}: k-axis length mismatch")
    qc.assert_finite(amp, str(amp_path))
    m = _read_fixed_m(run_dir)
    lmax = amp.shape[1] - 1
    Y = np.array([_sph_harm_y(l, m, theta, 0.0).real for l in range(lmax + 1)])  # (lmax+1, N_theta)
    chi = amp @ Y  # (N_k, N_theta)
    pmd = (k[:, None] * np.abs(chi) ** 2)[:, :, None]
    phi = np.array([0.0])
    _check_pmd(pmd, k, theta, phi, f"{name} linear reconstruction ({amp_path})")
    return Stage(name=name, pmd=pmd, k=k, theta=theta, phi=phi,
                 data_path=amp_path, axes_path=axes_path,
                 kind=f"linear reconstruction from {amp_path.name}, fixed m={m}, own theta axis, phi=0 only")


def load_bare_tsurff(run_dir: Path) -> Stage:
    run_dir = Path(run_dir)
    candidates = []
    for stage_dir in (run_dir / "postpass" / "tsurff_taup", run_dir / "postpass" / "tsurff"):
        candidates.append(("amp", stage_dir / "tsurff_amplitude.npy"))
        candidates.append(("direct", stage_dir / "pmd.npy"))
    for kind, path in candidates:
        if path.is_file():
            if kind == "amp":
                with np.load(path.with_name("pmd_axes.npz"), allow_pickle=False) as axes:
                    partial_waves = "theta_arr" not in axes and "m" in axes
                if partial_waves:
                    return _load_linear_reconstruction(
                        path, run_dir, run_dir / "postpass" / "pmd" / "pmd_axes.npz", "bare_tsurff")
                return _load_amplitude_pmd(path, "bare_tsurff",
                                            "bare t-SURFF amplitude at tau_p, pmd = k|amplitude|^2, no i-SURFV correction")
            return _load_direct_pmd(path, "bare_tsurff", "bare t-SURFF pmd.npy saved directly, no i-SURFV correction")
    tried = [str(p) for _, p in candidates]
    raise FileNotFoundError(f"no bare t-SURFF artifact under {run_dir}/postpass: tried {tried}")


def load_corrected_isurfv(run_dir: Path) -> Stage:
    run_dir = Path(run_dir)
    candidates = [
        run_dir / "postpass" / "pmd_isurfv" / "pmd.npy",
        run_dir / "postpass" / "isurfv" / "pmd_isurfv.npy",
        run_dir / "postpass" / "pmd" / "pmd.npy",  # linear-polarization CLI layout (longwave/hhg)
    ]
    for c in candidates:
        if c.is_file():
            return _load_direct_pmd(c, "corrected_isurfv", f"t-SURFF+i-SURFV corrected pmd ({c.name})")
    raise FileNotFoundError(f"no corrected i-SURFV pmd under {run_dir}/postpass: tried {candidates}")


def load_coulomb_isurfc(run_dir: Path) -> Stage:
    run_dir = Path(run_dir)
    stage_dir = run_dir / "postpass" / "isurfc"
    direct = stage_dir / "pmd_isurfc.npy"
    if direct.is_file():
        return _load_direct_pmd(direct, "coulomb_isurfc", "i-SURFC pmd_isurfc.npy saved directly")
    amp = stage_dir / "isurfc_amplitude.npy"
    if amp.is_file():
        return _load_linear_reconstruction(amp, run_dir, amp.with_name("pmd_axes.npz"), "coulomb_isurfc")
    raise FileNotFoundError(f"no Coulomb i-SURFC artifact under {stage_dir}: tried {direct}, {amp}")


ROLE_LOADERS = {
    "tsurff_taup": load_bare_tsurff,
    "bare_tsurff": load_bare_tsurff,
    "isurfv": load_corrected_isurfv,
    "corrected_isurfv": load_corrected_isurfv,
    "isurfc": load_coulomb_isurfc,
    "coulomb_isurfc": load_coulomb_isurfc,
}


def as_2d(stage: Stage):
    """Squeeze the degenerate angular axis and report the observed geometry.
    Returns (map2d[N_k, N_angle], angle_axis, periodic, geometry_label)."""
    if stage.theta.size == 1 and stage.phi.size > 1:
        return stage.pmd[:, 0, :], stage.phi, True, "planar(phi)"
    if stage.phi.size == 1 and stage.theta.size > 1:
        return stage.pmd[:, :, 0], stage.theta, False, "linear(theta)"
    if stage.theta.size == 1 and stage.phi.size == 1:
        raise ValueError(f"{stage.name} ({stage.data_path}): both theta and phi are degenerate "
                          "(single point); no angular cut is possible")
    raise ValueError(f"{stage.name} ({stage.data_path}): ambiguous geometry, "
                      f"theta has {stage.theta.size} points and phi has {stage.phi.size} points, "
                      "both greater than one")


# ─── Metadata / provenance ───────────────────────────────────────────────────

def _laser_keys(cfg: dict) -> list[str]:
    return ["polarisation", *[k for k in LASER_KEYS
        if (cfg.get("laser2") is not None or not k.startswith("laser2_"))
        and (k != "ramp_cycles" or cfg.get("envelope") == "flat-top-sin2")
        and (k != "laser2_ramp_cycles" or cfg.get("laser2_envelope") == "flat-top-sin2")
        and (cfg["polarisation"] != "linear" or k not in ("ellipticity", "helicity", "pulse_window"))]]


def _load_run_metadata(run_dir: Path) -> dict:
    cfg_path = run_dir / "propagation" / "run_config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"missing {cfg_path}; cannot compare laser/target/numerics metadata")
    cfg = json.loads(cfg_path.read_text())
    state_source = cfg_path
    if cfg.get("initial_state") is None:
        state_source = run_dir / "ground" / "run_config.json"
        cfg["initial_state"] = json.loads(state_source.read_text()).get("resolved_initial_state")
        if cfg["initial_state"] is None:
            raise ValueError(f"{state_source}: no resolved initial state recorded")
    cfg["initial_state_source"] = str(state_source)
    laser_keys = _laser_keys(cfg)
    missing = [k for k in (*laser_keys, *TARGET_KEYS, *HAMILTONIAN_KEYS, *NUMERICS_KEYS) if k not in cfg]
    if missing:
        raise KeyError(f"{cfg_path}: missing expected fields {missing}")
    return cfg


def _reference_status(run_dir: Path) -> dict:
    prov_path = run_dir / "provenance.json"
    if not prov_path.is_file():
        return {"reference_status": "not recorded", "provenance_path": None, "limitations": []}
    prov = json.loads(prov_path.read_text())
    return {
        "reference_status": prov.get("reference_status", "not recorded"),
        "provenance_path": str(prov_path),
        "limitations": prov.get("limitations", []),
    }


def compare_metadata(surface_run: Path, coulomb_run: Path) -> dict:
    ms, mc = _load_run_metadata(Path(surface_run)), _load_run_metadata(Path(coulomb_run))
    laser_keys = list(dict.fromkeys([*_laser_keys(ms), *_laser_keys(mc)]))

    laser_mismatches = [
        {"key": key, "surface": ms.get(key), "coulomb": mc.get(key)}
        for key in laser_keys if not _close(ms.get(key), mc.get(key))
    ]
    if laser_mismatches:
        raise ValueError(
            "surface_run and coulomb_run do not share the same effective laser field; "
            f"comparison requires a matched laser. Mismatches: {_native(laser_mismatches)}"
        )
    if not all(ms[k] == mc[k] for k in TARGET_KEYS):
        raise ValueError(f"surface_run and coulomb_run targets or initial states differ: "
                          f"{[(k, ms[k], mc[k]) for k in TARGET_KEYS if ms[k] != mc[k]]}")

    numerics_warnings = [
        f"{key} differs: surface={ms[key]!r} coulomb={mc[key]!r}"
        for key in NUMERICS_KEYS if not _close(ms[key], mc[key])
    ]
    informational = {
        key: {"surface": ms.get(key), "coulomb": mc.get(key)}
        for key in INFORMATIONAL_LASER_KEYS
    }

    return _native({
        "laser": {key: ms[key] for key in laser_keys},
        "target": {key: ms[key] for key in TARGET_KEYS},
        "initial_state_sources": {"surface": ms["initial_state_source"],
                                  "coulomb": mc["initial_state_source"]},
        "laser_informational_only": informational,
        "laser_informational_note": (
            "wavelength_nm/intensity_Wcm2 are nominal single-colour fields recorded by the "
            "run config; they are not compared for the same-laser gate above because the "
            "propagated field is the composite two-pulse field described by omega0_au/E0_au "
            "and the laser2_* fields."
        ),
        "hamiltonian_intentionally_different": {
            key: {"surface": ms[key], "coulomb": mc[key]} for key in HAMILTONIAN_KEYS
        },
        "hamiltonian_note": (
            "The surface run truncates the potential inside the extraction surface "
            "(t-SURFF/i-SURFV requirement); the Coulomb run keeps an untruncated tail "
            "(i-SURFC requirement). These are never the same Hamiltonian by construction; "
            "differences below are descriptive method/geometry comparisons, not a "
            "matched-Hamiltonian accuracy error."
        ),
        "numerics_warnings": numerics_warnings,
        "surface_provenance": _reference_status(Path(surface_run)),
        "coulomb_provenance": _reference_status(Path(coulomb_run)),
    })


# ─── Numerical comparison: reuse qprop_compare's interpolation/coverage code ─

def _cell_widths(x: np.ndarray) -> np.ndarray:
    if x.size == 1:
        return np.array([1.0])
    mid = (x[:-1] + x[1:]) / 2
    edges = np.r_[x[0] - (mid[0] - x[0]), mid, x[-1] + (x[-1] - mid[-1])]
    return np.diff(edges)


def _phase_space_weight(k: np.ndarray, angle: np.ndarray, periodic: bool) -> tuple[np.ndarray, str]:
    """dP = (dP/dE dOmega) * k dk * dOmega is the flux increment the stored
    array represents; weighting the L2 comparison by this measure (rather than
    the raw array's uniform elementwise weight) values each grid cell by how
    much detected probability it actually carries."""
    dk = _cell_widths(k)
    if periodic:
        diffs = np.diff(angle)
        if not np.allclose(diffs, diffs[0], rtol=1e-6, atol=1e-9):
            raise ValueError("non-uniform periodic angular grid: cannot assign a single dphi weight")
        dangle = np.full(angle.size, diffs[0])
        measure = "k * dk * dphi (periodic azimuth; dP = (dP/dE dOmega) k dk dphi is the in-plane flux increment)"
    else:
        dtheta = _cell_widths(angle)
        dangle = np.sin(angle) * dtheta
        measure = "k * dk * sin(theta) * dtheta (dOmega = sin(theta) dtheta at the saved phi)"
    return k[:, None] * dk[:, None] * dangle[None, :], measure


def _weighted_rel_l2(full: np.ndarray, ref: np.ndarray, weight: np.ndarray, mask: np.ndarray):
    if not mask.any():
        return None
    den = float(np.sqrt(np.sum(weight[mask] * ref[mask] ** 2)))
    if den <= 0:
        return None
    num = float(np.sqrt(np.sum(weight[mask] * (full[mask] - ref[mask]) ** 2)))
    return num / den


def _domain_note(name_a: str, k_a: np.ndarray, name_b: str, k_b: np.ndarray) -> str:
    parts = []
    if k_a.min() < k_b.min() - 1e-12:
        parts.append(f"{name_b} excludes k<{k_b.min():.6g} present in {name_a}")
    if k_b.min() < k_a.min() - 1e-12:
        parts.append(f"{name_a} excludes k<{k_a.min():.6g} present in {name_b}")
    if k_a.max() > k_b.max() + 1e-12:
        parts.append(f"{name_b} excludes k>{k_b.max():.6g} present in {name_a}")
    if k_b.max() > k_a.max() + 1e-12:
        parts.append(f"{name_a} excludes k>{k_a.max():.6g} present in {name_b}")
    return "; ".join(parts) if parts else "k domains match"


def _phi_note(name_a: str, phi_a: np.ndarray, name_b: str, phi_b: np.ndarray) -> str:
    def has_dup(phi):
        return phi.size > 1 and np.isclose(phi[-1] - phi[0], 2 * np.pi, atol=1e-6)
    a_dup, b_dup = has_dup(phi_a), has_dup(phi_b)
    if a_dup and not b_dup:
        return f"{name_a} includes the duplicate phi=2*pi endpoint ({phi_a.size} pts); {name_b} omits it ({phi_b.size} pts)"
    if b_dup and not a_dup:
        return f"{name_b} includes the duplicate phi=2*pi endpoint ({phi_b.size} pts); {name_a} omits it ({phi_a.size} pts)"
    return "phi endpoint convention matches"


def _pairwise_metrics(candidate_name: str, candidate_k, candidate_angle, candidate_map,
                       reference_name: str, reference_k, reference_angle, reference_map,
                       periodic: bool, low_k_max: float) -> dict:
    """Interpolates the candidate onto the named physical reference's own
    grid and normalizes by the reference, always -- regardless of which
    array happens to have more or fewer sample points. Grid/point-count is
    never used to pick which side denominates the metric: swapping which
    run has the finer grid must not silently change what "percent
    difference" means or relabel the reference."""
    ref_name, ref_k, ref_angle, ref_z = reference_name, reference_k, reference_angle, reference_map
    other_name, other_k, other_angle, other_z = candidate_name, candidate_k, candidate_angle, candidate_map

    res = qc.compare_map(ref_k, ref_angle, ref_z, other_z, other_k, other_angle, periodic=periodic)
    full, refz = res["gpu_interp_full"], res["ref_z"]
    mask = np.isfinite(full)

    kmask = ref_k <= low_k_max
    if not kmask.any():
        raise ValueError(f"low_k_max={low_k_max} excludes the entire reference k-grid "
                          f"[{ref_k.min()}, {ref_k.max()}]")
    lowk_mask = mask & kmask[:, None]
    if not lowk_mask.any():
        raise ValueError(f"{candidate_name} vs {reference_name}: no finite overlap with k<={low_k_max}")
    lowk = qc._metrics(full[lowk_mask], refz[lowk_mask])

    head_kmask = ref_k > HEADLINE_K_MIN_AU
    if not head_kmask.any():
        raise ValueError(f"headline cutoff k>{HEADLINE_K_MIN_AU} excludes the entire reference k-grid "
                          f"[{ref_k.min()}, {ref_k.max()}]")
    head_mask = mask & head_kmask[:, None]
    if not head_mask.any():
        raise ValueError(f"{candidate_name} vs {reference_name}: no finite overlap with k>{HEADLINE_K_MIN_AU}")
    headline = qc._metrics(full[head_mask], refz[head_mask])

    weight, measure = _phase_space_weight(ref_k, ref_angle, periodic)
    weighted_full = _weighted_rel_l2(full, refz, weight, mask)
    weighted_lowk = _weighted_rel_l2(full, refz, weight, lowk_mask)
    weighted_headline = _weighted_rel_l2(full, refz, weight, head_mask)

    return _native({
        "reference_grid": ref_name,
        "headline": {
            "k_min_au": HEADLINE_K_MIN_AU,
            "rel_l2": headline["rel_l2"], "rel_l2_percent": headline["rel_l2"] * 100.0,
            "rel_l2_shape": headline["rel_l2_shape"], "max_rel_error": headline["max_rel_error"],
            "n_points": headline["n_points"],
            "coverage": float(head_mask.sum() / (head_kmask.sum() * ref_angle.size)),
        },
        "raw": {
            "rel_l2": res["rel_l2"], "rel_l2_percent": res["rel_l2"] * 100.0,
            "rel_l2_shape": res["rel_l2_shape"], "max_rel_error": res["max_rel_error"],
            "n_points": res["n_points"],
        },
        "low_k": {
            "low_k_max": low_k_max,
            "rel_l2": lowk["rel_l2"], "rel_l2_percent": lowk["rel_l2"] * 100.0,
            "rel_l2_shape": lowk["rel_l2_shape"], "max_rel_error": lowk["max_rel_error"],
            "n_points": lowk["n_points"],
            "coverage": float(lowk_mask.sum() / (kmask.sum() * ref_angle.size)),
        },
        "weighted": {
            "measure": measure,
            "rel_l2": weighted_full,
            "rel_l2_low_k": weighted_lowk,
            "rel_l2_headline": weighted_headline,
        },
        "grid": {
            "domain_note": _domain_note(ref_name, ref_k, other_name, other_k),
            "phi_note": _phi_note(ref_name, ref_angle, other_name, other_angle) if periodic else None,
            "coverage": res["coverage"],
            "interpolated": res["interpolated"],
            "domain": res["domain"],
            "ref_domain": res["ref_domain"],
        },
    })


# ─── Morales-style signed cut (kx at phi=0/pi, or kz at theta=0/pi) ─────────

def _interp_angle_slice(map2d: np.ndarray, angle: np.ndarray, target: float, periodic: bool):
    """Value at exactly `target` for every k row. Uses the exact grid point
    when present (tolerance 1e-9); otherwise interpolates explicitly between
    the two bracketing angle samples and discloses that fact."""
    if periodic:
        ext_angle = np.concatenate([angle, [angle[0] + 2 * np.pi]])
        ext_map = np.concatenate([map2d, map2d[:, :1]], axis=1)
        t = (target - angle[0]) % (2 * np.pi) + angle[0]
    else:
        ext_angle, ext_map, t = angle, map2d, target
    idx = int(np.argmin(np.abs(ext_angle - t)))
    if abs(ext_angle[idx] - t) < 1e-9:
        return ext_map[:, idx].copy(), False, float(ext_angle[idx])
    j = int(np.clip(np.searchsorted(ext_angle, t), 1, len(ext_angle) - 1))
    a0, a1 = ext_angle[j - 1], ext_angle[j]
    w = (t - a0) / (a1 - a0)
    val = ext_map[:, j - 1] * (1 - w) + ext_map[:, j] * w
    return val, True, float(t)


def signed_cut(map2d: np.ndarray, k: np.ndarray, angle: np.ndarray, periodic: bool) -> dict:
    """Signed-k Morales-style cut: -k from angle=pi (reversed), a NaN break at
    the origin (the k grid starts at k_min, not 0; the gap must not be drawn
    as a connected segment), then +k from angle=0. Planar geometry gives a
    signed kx cut at ky=0; linear geometry gives a signed kz cut along the
    polarisation axis. Neither endpoint is assumed to be an exact grid point:
    both are looked up via `_interp_angle_slice` and the interpolation status
    is disclosed."""
    v0, interp0, actual0 = _interp_angle_slice(map2d, angle, 0.0, periodic)
    vpi, interppi, actualpi = _interp_angle_slice(map2d, angle, np.pi, periodic)
    return {
        "k": np.concatenate([-k[::-1], [np.nan], k]),
        "v": np.concatenate([vpi[::-1], [np.nan], v0]),
        "interpolated_zero": interp0, "angle_zero_actual": actual0,
        "interpolated_pi": interppi, "angle_pi_actual": actualpi,
    }


# ─── Plotting ─────────────────────────────────────────────────────────────

def _plot_accuracy(report_dir: Path, geometry_label: str,
                    bare, corrected, coulomb, cuts: dict, low_k_max: float, width_factor: float) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    (k_b, a_b, z_b), (k_c, a_c, z_c), (k_x, a_x, z_x) = bare, corrected, coulomb
    labels = [r"bare t-SURFF ($\tau_p$)",
              rf"t-SURFF+i-SURFV ($f_w={width_factor:g}$)", "i-SURFC (Coulomb)"]

    def edges(axis):
        if axis.size == 1:
            return np.array([axis[0] - 0.5, axis[0] + 0.5])
        mid = (axis[:-1] + axis[1:]) / 2
        return np.r_[axis[0] - (mid[0] - axis[0]), mid, axis[-1] + (axis[-1] - mid[-1])]

    def xy(k, a):
        ke, ae = edges(k), edges(a)
        ke[0] = max(0.0, ke[0])
        kk, aa = np.meshgrid(ke, ae, indexing="ij")
        return kk * np.cos(aa), kk * np.sin(aa)

    ref_k, ref_a, ref_z = k_x, a_x, z_x
    periodic = geometry_label.startswith("planar")
    def onto_ref(k, a, z):
        if np.array_equal(k, ref_k) and np.array_equal(a, ref_a):
            return z
        return qc.compare_map(ref_k, ref_a, ref_z, z, k, a, periodic=periodic)["gpu_interp_full"]

    bare_on_ref, corr_on_ref = onto_ref(k_b, a_b, z_b), onto_ref(k_c, a_c, z_c)
    diff_bare, diff_corr = np.abs(bare_on_ref - ref_z), np.abs(corr_on_ref - ref_z)

    vmax = max(np.nanmax(z_b), np.nanmax(z_c), np.nanmax(z_x))
    norm = LogNorm(max(vmax * 1e-6, 1e-300), vmax)
    dvmax = max(np.nanmax(diff_bare[np.isfinite(diff_bare)]) if np.isfinite(diff_bare).any() else 0.0,
                np.nanmax(diff_corr[np.isfinite(diff_corr)]) if np.isfinite(diff_corr).any() else 0.0)
    dnorm = LogNorm(max(dvmax * 1e-6, 1e-300), dvmax) if dvmax > 0 else None

    fig, axs = plt.subplots(1, 5, figsize=(24, 5), constrained_layout=True)
    for ax, (k, a, z), title in zip(axs[:3], [(k_b, a_b, z_b), (k_c, a_c, z_c), (k_x, a_x, z_x)], labels):
        x, y = xy(k, a)
        pc = ax.pcolormesh(x, y, np.maximum(z, norm.vmin), norm=norm, cmap="viridis", shading="flat", rasterized=True)
        ax.set(title=title, aspect="equal", xlabel=r"$k_x$" if geometry_label.startswith("planar") else r"$k_z$")
    axs[0].set_ylabel(r"$k_y$" if geometry_label.startswith("planar") else r"$k_\perp$")
    fig.colorbar(pc, ax=axs[:3].tolist(), shrink=0.85, label=r"$k|a|^2$ (common absolute scale)")

    xr, yr = xy(ref_k, ref_a)
    for ax, diff, title in zip(axs[3:], [diff_bare, diff_corr],
                                ["|bare t-SURFF interp - i-SURFC|", "|t-SURFF+i-SURFV interp - i-SURFC|"]):
        if dnorm is not None:
            pcd = ax.pcolormesh(xr, yr, np.ma.masked_invalid(np.maximum(diff, dnorm.vmin)),
                                 norm=dnorm, cmap="viridis", shading="flat", rasterized=True)
        else:
            pcd = ax.pcolormesh(xr, yr, diff, cmap="viridis", shading="flat", rasterized=True)
        ax.set(title=title, aspect="equal")
    if dnorm is not None:
        fig.colorbar(pcd, ax=axs[3:].tolist(), shrink=0.85, label="abs. diff. (interpolated onto i-SURFC grid)")
    fig.suptitle("Truncated-potential vs full-Coulomb extraction; different Hamiltonians, same laser")
    maps_png = report_dir / "accuracy_momentum_maps.png"
    fig.savefig(maps_png, dpi=180)
    plt.close(fig)

    positive_min = max(float(k[k > 0].min()) for k in (k_b, k_c, k_x))
    common_max = min(float(k.max()) for k in (k_b, k_c, k_x))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    colors = ["C0", "C3", "C1"]
    for col, ax in enumerate(axes):
        upper = common_max if col == 0 else min(low_k_max, common_max)
        for label, color, cut in zip(labels, colors, (cuts["bare"], cuts["corrected"], cuts["coulomb"])):
            visible = (np.abs(cut["k"]) >= positive_min) & (np.abs(cut["k"]) <= upper)
            values = np.where(visible & (cut["v"] > 0), cut["v"], np.nan)
            ax.semilogy(cut["k"], values, color=color, lw=1.4, label=label)
        ax.grid(alpha=0.3, which="both")
        ax.set_xlim(-upper, upper)
        ax.set_xlabel(r"$k_x$ (a.u.), $k_y=0$" if periodic
                       else r"$k_z$ (a.u.), $k_\perp=0$")
        ax.set_ylabel(r"$dP/(dE\,d\Omega)$")
        ax.set_title("Full range" if col == 0 else rf"Low momentum: $|k|\leq {upper:g}$")
    axes[0].legend(fontsize=9)
    fig.suptitle(rf"Absolute-yield cuts; common domain {positive_min:g} $\leq |k| \leq$ {common_max:g} a.u.")
    cuts_png = report_dir / "accuracy_yield_cuts.png"
    fig.savefig(cuts_png, dpi=170)
    cuts_pdf = report_dir / "accuracy_yield_cuts.pdf"
    fig.savefig(cuts_pdf)
    plt.close(fig)

    return {"momentum_maps_png": str(maps_png), "yield_cuts_png": str(cuts_png),
            "yield_cuts_pdf": str(cuts_pdf),
            "cut_display_domain": [positive_min, common_max]}


# ─── Public API ──────────────────────────────────────────────────────────

def compare_accuracy(surface_run: Path, coulomb_run: Path, report_dir: Path, *,
                      low_k_max: float, no_plots: bool = False) -> dict:
    surface_run, coulomb_run, report_dir = Path(surface_run), Path(coulomb_run), Path(report_dir)
    if not (np.isfinite(low_k_max) and low_k_max > 0):
        raise ValueError(f"low_k_max must be finite and positive, got {low_k_max}")
    report_dir.mkdir(parents=True, exist_ok=True)

    bare = load_bare_tsurff(surface_run)
    corrected = load_corrected_isurfv(surface_run)
    coulomb = load_coulomb_isurfc(coulomb_run)

    metadata = compare_metadata(surface_run, coulomb_run)
    resolvent_meta = surface_run / "postpass" / "isurfv" / "isurfv_meta.npz"
    with np.load(resolvent_meta, allow_pickle=False) as saved:
        width_factor = float(saved["isurfv_imag_width_factor"])
        metadata["surface_resolvent"] = {
            "width_factor": width_factor, "absorber_width_au": float(saved["W_im_res"]),
            "metadata_path": str(resolvent_meta), "metadata_sha256": _sha256(resolvent_meta),
        }

    map_b, ang_b, per_b, geom_b = as_2d(bare)
    map_c, ang_c, per_c, geom_c = as_2d(corrected)
    map_x, ang_x, per_x, geom_x = as_2d(coulomb)
    if not (geom_b == geom_c == geom_x):
        raise ValueError(f"geometry mismatch across stages: bare={geom_b} corrected={geom_c} coulomb={geom_x}")

    comparisons = {
        "bare_tsurff_vs_isurfc": _pairwise_metrics(
            "bare_tsurff", bare.k, ang_b, map_b, "coulomb_isurfc", coulomb.k, ang_x, map_x, per_b, low_k_max),
        "corrected_isurfv_vs_isurfc": _pairwise_metrics(
            "corrected_isurfv", corrected.k, ang_c, map_c, "coulomb_isurfc", coulomb.k, ang_x, map_x, per_c, low_k_max),
        "bare_tsurff_vs_corrected_isurfv": _pairwise_metrics(
            "bare_tsurff", bare.k, ang_b, map_b, "corrected_isurfv", corrected.k, ang_c, map_c, per_b, low_k_max),
    }

    cuts = {
        "bare": signed_cut(map_b, bare.k, ang_b, per_b),
        "corrected": signed_cut(map_c, corrected.k, ang_c, per_c),
        "coulomb": signed_cut(map_x, coulomb.k, ang_x, per_x),
    }
    common_k_min = max(float(s.k[s.k > 0].min()) for s in (bare, corrected, coulomb))
    common_k_max = min(float(s.k.max()) for s in (bare, corrected, coulomb))
    for cut in cuts.values():
        outside = (np.abs(cut["k"]) < common_k_min) | (np.abs(cut["k"]) > common_k_max)
        cut["v"][outside] = np.nan

    stages = {"bare_tsurff": bare, "corrected_isurfv": corrected, "coulomb_isurfc": coulomb}
    sources = {
        name: {
            "data_path": str(s.data_path), "data_sha256": _sha256(s.data_path),
            "axes_path": str(s.axes_path), "axes_sha256": _sha256(s.axes_path),
            "kind": s.kind, "shape": list(s.pmd.shape),
        }
        for name, s in stages.items()
    }
    sources_path = report_dir / "accuracy_sources.json"
    sources_path.write_text(json.dumps(_native(sources), indent=2, sort_keys=False) + "\n")

    cuts_path = report_dir / "accuracy_cuts.npz"
    np.savez(
        cuts_path,
        common_k_min=common_k_min, common_k_max=common_k_max,
        bare_k=cuts["bare"]["k"], bare_v=cuts["bare"]["v"],
        corrected_k=cuts["corrected"]["k"], corrected_v=cuts["corrected"]["v"],
        coulomb_k=cuts["coulomb"]["k"], coulomb_v=cuts["coulomb"]["v"],
    )

    artifacts = {"sources_json": str(sources_path), "cuts_npz": str(cuts_path)}
    if not no_plots:
        artifacts.update(_plot_accuracy(
            report_dir, geom_b,
            (bare.k, ang_b, map_b), (corrected.k, ang_c, map_c), (coulomb.k, ang_x, map_x),
            cuts, low_k_max, width_factor,
        ))

    limitations = [
        "Different Hamiltonians by construction (truncated potential inside the surface vs "
        "an untruncated Coulomb tail); this is a method/geometry comparison, not a "
        "matched-Hamiltonian accuracy error.",
        f"Coulomb i-SURFC provenance reference_status={metadata['coulomb_provenance']['reference_status']!r}; "
        "not assumed converged, no dt/dr/lmax/R0 convergence scan is performed by this function.",
        "The weighted metric uses an approximate midpoint-edge trapezoidal quadrature over the "
        "saved (k, angle) grid, not the solver's own internal integration weights.",
        "No fitted amplitude scale or rotation is applied anywhere in this comparison.",
        "The low_k rel_l2 is a relative metric on a k<=low_k_max band, not an absolute-error "
        "decomposition: a large low_k percentage reflects the reference's own small norm over "
        "that band as much as any absolute discrepancy, and is not evidence that most of the "
        "absolute difference between methods lives at low k.",
        f"The headline rel_l2/shape/max_rel_error (the primary production/reference number) are "
        f"computed strictly over the reference grid's k>{HEADLINE_K_MIN_AU} a.u. band; k<={HEADLINE_K_MIN_AU} "
        f"a.u. is excluded from the headline (k={HEADLINE_K_MIN_AU} itself excluded, mask is k > cutoff, "
        "not >=). The unrestricted raw (full-domain) and low_k (k<=low_k_max) bands above remain "
        "available unchanged for context and are not replaced by this cutoff.",
        "Signed cuts omit values outside the shared positive momentum domain in both plots "
        "and NPZ arrays. The central gap contains NaN, never zero or an extrapolated value.",
    ]
    for name, cut in cuts.items():
        if cut["interpolated_zero"] or cut["interpolated_pi"]:
            limitations.append(
                f"{name} signed cut required disclosed angular interpolation "
                f"(zero: {cut['interpolated_zero']}, pi: {cut['interpolated_pi']}); "
                "Interpolation is used only for the directions flagged true above."
            )

    return _native({
        "status": "COMPARED",
        "surface_run": str(surface_run), "coulomb_run": str(coulomb_run),
        "geometry": geom_b, "low_k_max": low_k_max, "headline_k_min_au": HEADLINE_K_MIN_AU,
        "cut_domain": {"k_min": common_k_min, "k_max": common_k_max, "central_gap": "NaN"},
        "stages": sources,
        "metadata": metadata,
        "comparisons": comparisons,
        "artifacts": artifacts,
        "limitations": limitations,
    })


def compare_convergence(run_dir: Path, reference_dir: Path, role: str, low_k_max: float) -> dict:
    """Same-method, same-laser convergence diagnostic: compares `run_dir`
    against `reference_dir` (e.g. a finer grid, later extraction radius, or
    tighter solver tolerance) using the SAME stage loader and interpolation
    conventions as compare_accuracy. Emits raw metrics only; it deliberately
    never emits a pass/fail or "converged" verdict from a single pair -- that
    judgement needs a trend across more than one resolution."""
    run_dir, reference_dir = Path(run_dir), Path(reference_dir)
    if not (np.isfinite(low_k_max) and low_k_max > 0):
        raise ValueError(f"low_k_max must be finite and positive, got {low_k_max}")
    loader = ROLE_LOADERS.get(role)
    if loader is None:
        raise ValueError(f"unknown role {role!r}; choose from {sorted(set(ROLE_LOADERS))}")

    stage_run, stage_ref = loader(run_dir), loader(reference_dir)
    map_run, ang_run, per_run, geom_run = as_2d(stage_run)
    map_ref, ang_ref, per_ref, geom_ref = as_2d(stage_ref)
    if geom_run != geom_ref:
        raise ValueError(f"geometry mismatch: {run_dir} is {geom_run}, {reference_dir} is {geom_ref}")

    meta_run, meta_ref = _load_run_metadata(run_dir), _load_run_metadata(reference_dir)
    laser_mismatches = [
        {"key": key, "run": meta_run[key], "reference": meta_ref[key]}
        for key in LASER_KEYS if not _close(meta_run[key], meta_ref[key])
    ]
    if laser_mismatches:
        raise ValueError(
            "Convergence comparison requires the same laser between run_dir and reference_dir; "
            f"mismatches: {_native(laser_mismatches)}"
        )
    numerics_diff = {
        key: {"run": meta_run[key], "reference": meta_ref[key]}
        for key in NUMERICS_KEYS if not _close(meta_run[key], meta_ref[key])
    }

    metrics = _pairwise_metrics(str(run_dir), stage_run.k, ang_run, map_run,
                                 str(reference_dir), stage_ref.k, ang_ref, map_ref, per_run, low_k_max)

    return _native({
        "status": "COMPARED",
        "role": role, "run_dir": str(run_dir), "reference_dir": str(reference_dir),
        "run_source": str(stage_run.data_path), "run_source_sha256": _sha256(stage_run.data_path),
        "reference_source": str(stage_ref.data_path), "reference_source_sha256": _sha256(stage_ref.data_path),
        "geometry": geom_run,
        "numerics_diff": numerics_diff,
        "comparison": metrics,
        "note": (
            "Convergence diagnostic only: no pass/fail threshold is applied here. A single "
            "pair does not establish convergence; judge it from the trend across more than "
            "one resolution/tolerance/extraction-radius change."
        ),
    })
