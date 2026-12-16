"""Human- and machine-readable report builder for the fixed five-case HASTA
validation campaign (longwave, hhg, attoclock, vortex, lissajous).

Consumes the runtime report dict assembled by ``run_validation.py``'s
campaign runner (schema_version=1: ``hardware``, ``provenance``, ``cases``)
and produces, under a caller-supplied ``report_dir``:

  * ``report.json``  -- the same schema, enriched with per-case comparisons,
    timings, provenance and field diagnostics.
  * ``report.md``    -- a narrative report with the same content as tables.
  * a terminal summary printed by :func:`build_report`.
  * PNG+PDF plots and NPZ/JSON sources for every comparison actually run.

Guiding rules, enforced throughout:

  * Never fabricate a result. A run whose status is not ``RAN``/``AVAILABLE``,
    or whose ``output`` directory does not actually exist on disk, is skipped
    with an explicit machine-readable reason -- never estimated,
    interpolated across cases, or silently dropped.
  * Never emit an automated PASS/FAIL or "converged" verdict. Each case's
    ``reference_status`` is copied verbatim from the campaign manifest; this
    module only adds descriptive metrics.
  * Reuse the existing, reviewed comparison code (:mod:`qprop_compare`,
    :mod:`accuracy_compare`) rather than re-deriving interpolation, weighting
    or plotting conventions.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import sys
import types
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

_VALIDATION_DIR = Path(__file__).resolve().parent
if str(_VALIDATION_DIR) not in sys.path:
    sys.path.insert(0, str(_VALIDATION_DIR))
import accuracy_compare as ac  # noqa: E402
import qprop_compare as qc  # noqa: E402

RELEASE_DIR = _VALIDATION_DIR.parent
REFERENCES_DIR = _VALIDATION_DIR / "references"

# Every case's angular axis convention, mirroring run_validation.py/
# accuracy_compare.py: linear (longwave) PMDs are stored on (k, theta);
# every elliptical/circular case and HHG (no angular axis) use phi.
ANGLE_BY_CASE = {"longwave": "theta", "hhg": None, "attoclock": "phi", "vortex": "phi", "lissajous": "phi"}
OBSERVABLE_BY_CASE = {"longwave": "pmd", "hhg": "hhg", "attoclock": "pmd", "vortex": "pmd", "lissajous": "pmd"}
RUN_STATUS_OK = ("RAN", "AVAILABLE")

# Features that legitimately existed in prior HASTA validation work but are
# NOT part of this fixed five-case campaign. Listed explicitly so a reader
# never mistakes "absent from this report" for "forgotten" -- and so this
# module never invents a row for something that was not actually run here.
NOT_APPLICABLE_FEATURES = [
    {
        "item": "BiCGSTAB warm-start ablation (cubic warm-start on vs off)",
        "status": "not part of this fixed five-case campaign",
        "reason": "No warm-start ablation runs exist under validation/campaign.toml. Cubic warm-start "
                  "behaviour is a fixed solver default for every run here, not a swept variable.",
    },
    {
        "item": "Second-pulse on-off ablation",
        "status": "not part of this fixed five-case campaign",
        "reason": "The recorded laser2/laser2_envelope/laser2_ellipticity fields are part of each case's fixed "
                  "field definition, not a swept ablation; no second-pulse on-vs-off comparison run exists here.",
    },
    {
        "item": "dt / dr / lmax / R0 convergence scans",
        "status": "not run (explicit user directive)",
        "reason": "This campaign runs one fixed high-accuracy production point and one fixed large-reference "
                  "point per PMD case, not a resolution ladder. reference_status is reported verbatim per "
                  "case and is never upgraded to 'converged' by this report.",
    },
    {
        "item": "GPU campaign launch (fresh propagation of the 8 new PMD decks)",
        "status": "not launched by this report",
        "reason": "Per explicit user directive, this tooling builds and validates decks/report machinery "
                  "only; it does not launch a GPU campaign. Any run reported as RAN reflects the runner's "
                  "own execution, not an action taken by campaign_report.py.",
    },
]


# ─────────────────────────── small generic helpers ───────────────────────────

def _native(value):
    """Recursively convert numpy/Path objects to plain JSON-serializable types."""
    if isinstance(value, dict):
        return {k: _native(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_native(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def _sha256(path: Path) -> str | None:
    path = Path(path)
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_json(path: Path | None) -> dict | None:
    if path is None:
        return None
    path = Path(path)
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text())
    except (json.JSONDecodeError, OSError):
        return None


def _read_toml(path: Path | None) -> dict | None:
    if path is None:
        return None
    path = Path(path)
    if not path.is_file():
        return None
    import tomllib
    try:
        with path.open("rb") as fh:
            return tomllib.load(fh)
    except (tomllib.TOMLDecodeError, OSError):
        return None


def _md_table(headers: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        cells = ["n/a" if c is None else str(c).replace("|", "\\|").replace("\n", "<br>") for c in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _fmt(x, nd=4):
    if x is None:
        return "n/a"
    if isinstance(x, float):
        return f"{x:.{nd}g}"
    return str(x)


def _fmt_pct(x, nd=4):
    if x is None:
        return "n/a"
    return f"{x * 100:.{nd}g}%"


# ─────────────────────────── run-directory discovery ─────────────────────────

RUN_FILE_MAP = {
    "config_used": "config_used.toml",
    "ground_run_config": "ground/run_config.json",
    "ground_timing": "ground/timing.json",
    "propagation_run_config": "propagation/run_config.json",
    "propagation_timing": "propagation/timing.json",
    "propagation_iterations": "propagation/bicgstab_iters.json",
    "propagation_times": "propagation/t_arr.npy",
    "propagation_vector_potential": "propagation/A_t.npy",
    "propagation_vector_potential_x": "propagation/A_x_t.npy",
    "propagation_vector_potential_y": "propagation/A_y_t.npy",
    "propagation_electric_field": "propagation/E_t.npy",
    "hhg_record": "propagation/hhg_record.npz",
    "campaign_run_metadata": "campaign_run_meta.json",
    "provenance": "provenance.json",
    "snapshot_checks": "snapshot_checks.json",
    "source_sha256": "source_sha256.json",
    "input_sha256": "input_sha256.json",
}

KEY_CONFIG_FIELDS = [
    "atom", "propagator_name", "dt", "lmax", "Nr", "rmax", "propagation_precision",
    "cutoff_Rco", "cutoff_smoothing", "R_im", "W_im", "V_im_max", "polarisation",
    "ellipticity", "helicity", "omega0_au", "E0_au", "wavelength_nm", "intensity_Wcm2",
    "envelope", "Ndur", "laser2", "laser2_envelope", "cep", "delay", "laser_start_TL",
    "snapshot_time_au", "pulse_end_au", "tau_p", "bicgstab_tol", "bicgstab_tol_effective", "bicgstab_maxiter",
    "Ip_au", "Up_au", "cutoff_omega_au", "deck",
]


def discover_run(output_dir: Path) -> dict:
    """Locate the known, explicitly-named files under one run's output_dir.
    Never a recursive/guessed search: a missing file is recorded as None,
    not silently substituted by something with a similar name."""
    files = {}
    for name, rel in RUN_FILE_MAP.items():
        p = output_dir / rel
        files[name] = p if p.is_file() else None
    postpass_dir = output_dir / "postpass"
    postpass_timings: dict[str, Path] = {}
    if postpass_dir.is_dir():
        for stage_dir in sorted(p for p in postpass_dir.iterdir() if p.is_dir()):
            t = stage_dir / "timing.json"
            if t.is_file():
                postpass_timings[stage_dir.name] = t
            for artifact in sorted(stage_dir.iterdir()):
                if artifact.is_file() and artifact.suffix in {".npy", ".npz", ".json"}:
                    files[f"postpass/{stage_dir.name}/{artifact.name}"] = artifact
    return {"root": output_dir, "files": files, "postpass_timings": postpass_timings}


def run_config_summary(layout: dict) -> dict | None:
    prop_path = layout["files"].get("propagation_run_config")
    if prop_path is None:
        return None
    cfg = _read_json(prop_path) or {}
    ground_cfg = _read_json(layout["files"].get("ground_run_config")) or {}
    summary = {k: cfg[k] for k in KEY_CONFIG_FIELDS if k in cfg}
    if "bound_energy_au" in ground_cfg:
        summary["bound_energy_au"] = ground_cfg["bound_energy_au"]
    summary["_source"] = str(prop_path)
    return summary


def timing_summary(layout: dict) -> dict:
    notes: list[str] = []
    ground_t = _read_json(layout["files"].get("ground_timing"))
    prop_t = _read_json(layout["files"].get("propagation_timing"))
    if ground_t is None:
        notes.append("no ground/timing.json: ground-state wall time unavailable")
    if prop_t is None:
        notes.append("no propagation/timing.json: propagation wall time unavailable")

    extraction: dict[str, float] = {}
    for stage, path in layout["postpass_timings"].items():
        data = _read_json(path)
        if data and "wall_time_s" in data:
            extraction[stage] = data["wall_time_s"]
        else:
            notes.append(f"postpass/{stage}/timing.json missing wall_time_s")
    extraction_total = sum(extraction.values()) if extraction else None
    if not extraction:
        notes.append("no postpass/*/timing.json files found: extraction wall time unavailable")

    ground_s = ground_t.get("wall_time_s") if ground_t else None
    prop_s = prop_t.get("wall_time_s") if prop_t else None
    total_s = None
    if ground_s is not None and prop_s is not None and extraction_total is not None:
        total_s = ground_s + prop_s + extraction_total
    else:
        notes.append("total_wall_s omitted: at least one of ground/propagation/extraction timing is "
                     "missing (never estimated or padded with a substituted default)")

    n_steps = prop_t.get("n_steps") if prop_t else None
    per_step_ms = None
    if prop_s is not None and n_steps:
        per_step_ms = prop_s / n_steps * 1000.0
    else:
        notes.append("per_step_ms omitted: propagation wall time or n_steps unavailable")

    iteration_stats = None
    if ground_t:
        iteration_stats = {k: ground_t[k] for k in ("n_iters", "residual", "sigma_final", "singular_hits")
                            if k in ground_t}
    notes.append("iteration_stats covers the ground-state eigensolver. Propagation iteration "
                 "summaries and saved traces are reported separately from bicgstab_iters.json.")

    return {
        "ground_wall_s": ground_s,
        "propagation_wall_s": prop_s,
        "extraction_wall_s_by_stage": extraction,
        "extraction_wall_s_total": extraction_total,
        "total_wall_s": total_s,
        "n_steps": n_steps,
        "dt_au": prop_t.get("dt") if prop_t else None,
        "per_step_ms": per_step_ms,
        "lmax": prop_t.get("lmax") if prop_t else None,
        "Nr": prop_t.get("Nr") if prop_t else None,
        "iteration_stats": iteration_stats,
        "notes": notes,
    }


def provenance_summary(output_dir: Path, layout: dict, manifest_deck: str | None) -> dict:
    files = layout["files"]
    hashes = {name: {"path": str(p), "sha256": _sha256(p)} for name, p in files.items() if p is not None}

    manifest_deck_info = None
    if manifest_deck:
        dp = Path(manifest_deck)
        manifest_deck_info = {"path": str(dp), "sha256": _sha256(dp), "exists": dp.is_file()}

    prop_cfg = _read_json(files.get("propagation_run_config")) or {}
    historical_deck = prop_cfg.get("deck")
    deck_mismatch = None
    if historical_deck and manifest_deck and str(Path(historical_deck)) != str(Path(manifest_deck)):
        deck_mismatch = {
            "manifest_deck": str(manifest_deck),
            "historically_recorded_deck": str(historical_deck),
            "note": "These differ (e.g. a historical run executed under a remote staging path). The "
                    "effective config actually executed is config_used.toml under this run's own output "
                    "dir (hashed above), not either deck path string.",
        }

    provenance_json = _read_json(files.get("provenance"))
    source_sha_data = _read_json(files.get("source_sha256"))
    input_sha_data = _read_json(files.get("input_sha256"))

    return {
        "output_dir": str(output_dir),
        "manifest_deck": manifest_deck_info,
        "deck_mismatch": deck_mismatch,
        "file_hashes": hashes,
        "embedded_provenance_json": provenance_json,
        "source_sha256_entry_count": len(source_sha_data) if isinstance(source_sha_data, dict) else None,
        "input_sha256_entry_count": len(input_sha_data) if isinstance(input_sha_data, dict) else None,
        "note": "sha256 recorded only for files that exist on disk under this output_dir; a null hash "
                "means the file is genuinely absent, never a placeholder.",
    }


# ─────────────────────────── field reconstruction ─────────────────────────────
# Reuses the EXACT production field builders from gpu_tdse.pulses (not a
# re-derivation of the envelope formulas) via a numpy-only shim for the
# `cupy` import, since this workstation has no GPU/cupy installed.

_PULSES_CACHE: dict = {}


def _get_pulses_module():
    """Import gpu_tdse.pulses, preferring a REAL cupy if this host has one
    (GPU execution hosts do). Only when the plain import fails with
    ModuleNotFoundError for cupy do we install a numpy-only shim, and only
    for the duration of this one import: the shim is removed from
    sys.modules immediately afterward so it can never shadow a genuine
    `import cupy` elsewhere in this process (the already-imported
    gpu_tdse.pulses keeps its own direct reference to the shim object
    regardless, so removing it from sys.modules does not break pulses.py
    itself). Returns (module, error, used_shim)."""
    if "mod" in _PULSES_CACHE:
        return _PULSES_CACHE["mod"], _PULSES_CACHE["error"], _PULSES_CACHE["used_shim"]
    mod, error, used_shim = None, None, False
    had_real_cupy = "cupy" in sys.modules
    shim_installed = False
    release_src = RELEASE_DIR / "src"
    if str(release_src) not in sys.path:
        sys.path.insert(0, str(release_src))
    try:
        try:
            import gpu_tdse.pulses as pulses_mod
            mod = pulses_mod
        except ModuleNotFoundError as first_exc:
            if "cupy" not in str(first_exc):
                raise
            shim = types.ModuleType("cupy")
            shim.get_array_module = lambda arr: np
            sys.modules["cupy"] = shim
            shim_installed = True
            import gpu_tdse.pulses as pulses_mod
            mod = pulses_mod
            used_shim = True
    except Exception as exc:  # pragma: no cover -- environment dependent
        error = f"{type(exc).__name__}: {exc}"
    finally:
        if shim_installed and not had_real_cupy:
            sys.modules.pop("cupy", None)
    _PULSES_CACHE["mod"], _PULSES_CACHE["error"], _PULSES_CACHE["used_shim"] = mod, error, used_shim
    return mod, error, used_shim


def reconstruct_field(run_config: dict) -> dict:
    mod, error, used_shim = _get_pulses_module()
    if mod is None:
        return {"available": False, "reason": f"gpu_tdse.pulses unavailable: {error}"}

    required = ("omega0_au", "Ndur", "envelope", "polarisation")
    missing = [k for k in required if run_config.get(k) is None]
    if missing:
        return {"available": False, "reason": f"run_config missing required field(s): {missing}"}

    try:
        omega = float(run_config["omega0_au"])
        if run_config.get("E0_au") is not None:
            E0 = float(run_config["E0_au"])
        elif run_config.get("Up_au") is not None:
            E0 = float(math.sqrt(4.0 * float(run_config["Up_au"]) * omega ** 2))
        elif run_config.get("intensity_Wcm2") is not None:
            E0 = float(math.sqrt(float(run_config["intensity_Wcm2"]) / mod.Ia))
        else:
            return {"available": False, "reason": "run_config missing E0_au, Up_au, and intensity_Wcm2"}

        cep = float(run_config.get("cep", 0.0))
        linear = mod.LinearPulse.from_au(omega, E0, float(run_config["Ndur"]), cep)
        linear.ramp_cycles = float(run_config.get("ramp_cycles", 2.0))

        laser2_spec = run_config.get("laser2")
        laser2_linear = None
        if laser2_spec not in (None, "None"):
            if len(laser2_spec) != 4:
                return {"available": False,
                        "reason": "run_config 'laser2' is not a 4-tuple [lambda_nm, I_Wcm2, N_cycles, phi]"}
            laser2_linear = mod.LinearPulse(float(laser2_spec[0]), float(laser2_spec[1]), float(laser2_spec[2]), float(laser2_spec[3]))
            laser2_linear.ramp_cycles = float(run_config.get("laser2_ramp_cycles", 2.0))

        envelope = run_config["envelope"]
        laser2_envelope = run_config.get("laser2_envelope", "sin2")
        delay_TL = float(run_config.get("delay", 0.0))
        laser_start_TL = float(run_config.get("laser_start_TL", 0.0))
        polarisation = run_config["polarisation"]

        t_end = run_config.get("pulse_end_au") or run_config.get("snapshot_time_au")
        if not t_end:
            return {"available": False,
                    "reason": "run_config missing pulse_end_au/snapshot_time_au for the field time window"}
        t = np.linspace(0.0, float(t_end), 4001)

        if polarisation == "linear":
            A = np.asarray(mod.build_linear_A(t, linear, envelope=envelope, laser2=laser2_linear,
                                               laser2_envelope=laser2_envelope, delay_TL=delay_TL,
                                               laser_start_TL=laser_start_TL), dtype=float)
            E = np.asarray(mod.build_linear_E(t, linear, envelope=envelope, laser2=laser2_linear,
                                               laser2_envelope=laser2_envelope, delay_TL=delay_TL,
                                               laser_start_TL=laser_start_TL), dtype=float)
            components = {"A_z": A, "E_z": E}
            peak_A, peak_E = float(np.max(np.abs(A))), float(np.max(np.abs(E)))
        elif polarisation == "elliptical":
            ellipticity = float(run_config.get("ellipticity", 0.0))
            helicity = int(run_config.get("helicity", 1))
            pulse = mod.EllipticalPulse(linear=linear, ellipticity=ellipticity, helicity=helicity)
            laser2_pulse = None
            if laser2_linear is not None:
                laser2_ellipticity = float(run_config.get("laser2_ellipticity", 0.0))
                laser2_helicity = int(run_config.get("laser2_helicity", 1))
                laser2_angle = math.radians(float(run_config.get("laser2_angle_deg", 0.0)))
                laser2_pulse = mod.EllipticalPulse(linear=laser2_linear, ellipticity=laser2_ellipticity,
                                                 helicity=laser2_helicity, axis_angle=laser2_angle)
            Ax, Ay = mod.build_elliptical_A(t, pulse, envelope=envelope, laser2=laser2_pulse,
                                             laser2_envelope=laser2_envelope, delay_TL=delay_TL,
                                             laser_start_TL=laser_start_TL)
            Ex, Ey = mod.build_elliptical_E(t, pulse, envelope=envelope, laser2=laser2_pulse,
                                             laser2_envelope=laser2_envelope, delay_TL=delay_TL,
                                             laser_start_TL=laser_start_TL)
            Ax, Ay = np.asarray(Ax, float), np.asarray(Ay, float)
            Ex, Ey = np.asarray(Ex, float), np.asarray(Ey, float)
            components = {"A_x": Ax, "A_y": Ay, "E_x": Ex, "E_y": Ey}
            peak_A = float(np.max(np.sqrt(Ax ** 2 + Ay ** 2)))
            peak_E = float(np.max(np.sqrt(Ex ** 2 + Ey ** 2)))
        else:
            return {"available": False, "reason": f"unsupported polarisation {polarisation!r}"}

        if used_shim:
            method = ("Reconstructed with the production gpu_tdse.pulses builders (LinearPulse/"
                      "EllipticalPulse, build_linear_A/E, build_elliptical_A/E) imported from release/src. "
                      "No cupy/GPU is installed on this report-generation host, so a numpy-only "
                      "get_array_module shim was installed ONLY for this import and removed immediately "
                      "afterward; not a re-derivation of the field formulas.")
        else:
            method = ("Reconstructed with the production gpu_tdse.pulses builders (LinearPulse/"
                      "EllipticalPulse, build_linear_A/E, build_elliptical_A/E) imported from release/src "
                      "using this host's real cupy installation (no shim); not a re-derivation of the "
                      "field formulas.")
        return {
            "available": True, "reason": None, "t": t, "components": components,
            "peak_A_au": peak_A, "peak_E_au": peak_E, "used_cupy_shim": used_shim,
            "source": "reconstructed", "method": method,
        }
    except Exception as exc:
        return {"available": False, "reason": f"{type(exc).__name__}: {exc}"}


def plot_field(case: str, role: str, field: dict, out_dir: Path) -> dict | None:
    if not field.get("available"):
        return None
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t, comps = field["t"], field["components"]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, arr in comps.items():
        ax.plot(t, arr, lw=1.1, label=name)
    ax.set_xlabel("t (a.u.)")
    ax.set_ylabel("field (a.u.)")
    ax.set_title(f"{case} ({role}): {field.get('source', 'reconstructed')} field, "
                 f"peak|A|={_fmt(field.get('peak_A_au'))} a.u., "
                 f"peak|E|={_fmt(field.get('peak_E_au'))} a.u.")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    png, pdf = out_dir / f"{case}_{role}_field.png", out_dir / f"{case}_{role}_field.pdf"
    fig.savefig(png, dpi=160)
    fig.savefig(pdf)
    plt.close(fig)
    return {"png": str(png), "pdf": str(pdf)}

def load_authentic_field(layout: dict) -> dict | None:
    """Load recorded linear or planar fields; reconstruct only if absent."""
    prop_dir = layout["root"] / "propagation"
    t_path = prop_dir / "t_arr.npy"
    a_path = prop_dir / "A_t.npy"
    ax_path, ay_path = prop_dir / "A_x_t.npy", prop_dir / "A_y_t.npy"
    e_path = prop_dir / "E_t.npy"
    if not t_path.is_file():
        return None
    components = {}
    paths = [t_path]
    if a_path.is_file():
        components["A_z (authentic)"] = np.load(a_path)
        paths.append(a_path)
    elif ax_path.is_file() and ay_path.is_file():
        components["A_x (authentic)"] = np.load(ax_path)
        components["A_y (authentic)"] = np.load(ay_path)
        paths.extend((ax_path, ay_path))
    elif ax_path.is_file() or ay_path.is_file():
        raise ValueError(f"incomplete planar field record under {prop_dir}")
    else:
        return None
    t = np.load(t_path)
    if t.ndim != 1 or not np.isfinite(t).all():
        raise ValueError(f"invalid recorded field time grid: {t_path}")
    for name, values in components.items():
        if values.shape != t.shape or not np.isfinite(values).all():
            raise ValueError(f"{prop_dir}: invalid {name} samples")
    if "A_z (authentic)" in components:
        peak_A = float(np.max(np.abs(components["A_z (authentic)"])))
    else:
        peak_A = float(np.hypot(components["A_x (authentic)"], components["A_y (authentic)"]).max())
    peak_E = None
    if e_path.is_file():
        E = np.load(e_path)
        if E.shape == t.shape:
            components["E_z (authentic)"] = E
            peak_E = float(np.max(np.abs(E)))
        elif E.shape == (t.size, 2):
            components["E_x (authentic)"], components["E_y (authentic)"] = E[:, 0], E[:, 1]
            peak_E = float(np.hypot(E[:, 0], E[:, 1]).max())
        else:
            raise ValueError(f"invalid electric-field shape: {e_path}")
        if not np.isfinite(E).all():
            raise ValueError(f"non-finite electric-field samples: {e_path}")
        paths.append(e_path)
    return {
        "available": True, "reason": None, "t": t, "components": components,
        "peak_A_au": peak_A, "peak_E_au": peak_E, "used_cupy_shim": False, "source": "authentic",
        "method": "Loaded recorded " + ", ".join(p.name for p in paths) + "; not a reconstruction.",
    }


def _iteration_counts(data: dict) -> np.ndarray | None:
    counts = data.get("iters_per_step")
    if counts is None and "per_step" in data:
        counts = [row["iters"] for row in data["per_step"]]
    if counts is None:
        return None
    arr = np.asarray(counts, dtype=float)
    if (arr.ndim != 1 or not np.isfinite(arr).all() or np.any(arr < 0)
            or np.any(arr != np.floor(arr)) or arr.size != data.get("n_steps")):
        raise ValueError("invalid BiCGSTAB per-step counts or n_steps mismatch")
    return arr


def bicgstab_iteration_stats(layout: dict) -> dict:
    """Read real solver summaries; expose a trace only when counts were saved."""
    path = layout["root"] / "propagation" / "bicgstab_iters.json"
    data = _read_json(path)
    if not data or not data.get("n_steps"):
        return {"available": False, "trace_available": False,
                "reason": f"no completed-step diagnostics at {path}",
                "n_steps": None, "median": None, "p95": None, "max": None,
                "restarts": None, "failures": None}
    arr = _iteration_counts(data)
    if arr is not None:
        summary = {"median": float(np.median(arr)), "p95": float(np.percentile(arr, 95)),
                   "min": int(arr.min()), "max": int(arr.max())}
    elif all(k in data for k in ("median_iters", "p95_iters", "min_iters", "max_iters")):
        summary = {k: data[f"{k}_iters"] for k in ("median", "p95", "min", "max")}
    else:
        return {"available": False, "trace_available": False,
                "reason": f"no recognized iteration summary at {path}"}
    records = data.get("per_step")
    restarts = data.get("total_restarts")
    failures = data.get("n_failures")
    if records is not None:
        restarts = sum(row["restarts"] for row in records)
        failures = sum(not row["converged"] for row in records)
    return {
        "available": True, "reason": None, "n_steps": data["n_steps"], **summary,
        "trace_available": arr is not None,
        "trace_reason": None if arr is not None else "Only aggregate statistics were recorded; no time trace can be reconstructed.",
        "restarts": restarts, "failures": failures, "source": str(path),
        "solver_mode": data.get("solver_mode"),
        "eager_fallback_steps": data.get("eager_fallback_steps"),
        "n_nan_detected": data.get("n_nan_detected"),
    }


def plot_bicgstab(case: str, role: str, layout: dict, stats: dict, out_dir: Path) -> dict | None:
    if not stats.get("trace_available"):
        return None
    data = _read_json(Path(stats["source"]))
    iters = _iteration_counts(data)
    t_path = layout["root"] / "propagation" / "t_arr.npy"
    if t_path.is_file():
        edges = np.load(t_path)
        if edges.ndim != 1 or edges.size != iters.size + 1:
            raise ValueError(f"{t_path}: expected one time-grid endpoint per completed step plus the initial time")
        t = (edges[:-1] + edges[1:]) / 2
        xlabel = "step midpoint t (a.u.)"
    else:
        t = np.arange(1, iters.size + 1)
        xlabel = "step number (time grid unavailable)"
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(t, iters, lw=0.6, color="C0")
    ax.axhline(stats["median"], color="C1", ls="--", lw=1.2, label=f"median={stats['median']:.3g}")
    ax.axhline(stats["p95"], color="C3", ls="--", lw=1.2, label=f"p95={stats['p95']:.3g}")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("BiCGSTAB iterations / step")
    ax.set_title(f"{case} ({role}): per-step BiCGSTAB iteration count "
                 f"(restarts={stats.get('restarts')}, failures={stats.get('failures')})")
    ax.legend(fontsize=8)
    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    png = out_dir / f"{case}_{role}_bicgstab_iters.png"
    pdf = out_dir / f"{case}_{role}_bicgstab_iters.pdf"
    fig.savefig(png, dpi=150)
    fig.savefig(pdf)
    plt.close(fig)
    return {"png": str(png), "pdf": str(pdf)}


# ─────────────────────────── parity (HASTA vs Qprop) ──────────────────────────

def compare_parity(case: str, run_dir: Path, references_dir: Path) -> dict:
    ref = qc.load_reference(references_dir, case)
    if case == "hhg":
        return compare_hhg_parity(run_dir, ref)
    angle = ANGLE_BY_CASE[case]
    gz, gk, ga, path = qc.load_gpu_pmd(run_dir, angle=angle)
    res = qc.compare_map(ref["k"], ref[angle], ref["z"], gz, gk, ga, periodic=(angle == "phi"))
    return {
        "status": "COMPARED", "observable": f"PMD dP/(dE dOmega) = k|a|^2 on (k,{angle})",
        "gpu_source": str(path),
        "rel_l2": res["rel_l2"], "rel_l2_percent": res["rel_l2"] * 100.0,
        "rel_l2_shape": res["rel_l2_shape"], "rel_l2_shape_percent": res["rel_l2_shape"] * 100.0,
        "max_rel_error": res["max_rel_error"], "max_rel_error_percent": res["max_rel_error"] * 100.0,
        "n_points": res["n_points"], "coverage": res["coverage"],
        "domain": res["domain"], "ref_domain": res["ref_domain"], "interpolated": res["interpolated"],
        "_plot": {"kind": "pmd", "res": res, "angle": angle},
    }


def _masked_metrics(candidate: np.ndarray, reference: np.ndarray) -> dict:
    """Identical closed-form rel_l2/shape/max-error formula to
    qprop_compare._metrics, applied to a caller-selected band mask
    (qc.compare_curve has no subdomain argument)."""
    nr = float(np.linalg.norm(reference))
    ng = float(np.linalg.norm(candidate))
    if nr == 0:
        raise ValueError("reference has zero norm over the restricted band")
    rel_l2 = float(np.linalg.norm(candidate - reference) / nr)
    rel_l2_shape = float(np.linalg.norm((candidate / ng if ng else candidate) - reference / nr))
    max_rel_error = float(np.max(np.abs(candidate - reference)) / np.max(np.abs(reference)))
    return {
        "rel_l2": rel_l2, "rel_l2_percent": rel_l2 * 100.0,
        "rel_l2_shape": rel_l2_shape, "rel_l2_shape_percent": rel_l2_shape * 100.0,
        "max_rel_error": max_rel_error, "max_rel_error_percent": max_rel_error * 100.0,
        "n_points": int(reference.size),
    }


def hhg_band_from_config(run_config: dict) -> dict:
    """User-decided HHG headline band: 2*omega0 < omega < Ip + 3.17*Up
    (the fundamental itself is excluded, not just everything below it)."""
    omega0 = float(run_config["omega0_au"])
    E0 = float(run_config["E0_au"])
    if run_config.get("Ip_au") is not None:
        Ip = float(run_config["Ip_au"])
    else:
        be = run_config.get("bound_energy_au")
        Ip = abs(float(be)) if be is not None else 0.5
    Up = E0 ** 2 / (4.0 * omega0 ** 2)
    lo, hi = 2.0 * omega0, Ip + 3.17 * Up
    mismatch = None
    hi_config = run_config.get("cutoff_omega_au")
    if hi_config is not None and abs(float(hi_config) - hi) > 1e-6:
        mismatch = {"config_cutoff_omega_au": float(hi_config), "recomputed_Ip_plus_3p17Up": hi}
    return {
        "omega0_au": omega0, "E0_au": E0, "Ip_au": Ip, "Up_au": Up,
        "band_lo_au": lo, "band_hi_au": hi,
        "band_definition": "2*omega0 < omega < Ip + 3.17*Up (user decision; the fundamental at "
                            "omega0 is excluded, not just everything below it)",
        "config_cutoff_mismatch": mismatch,
    }


def compare_hhg_parity(run_dir: Path, ref: dict) -> dict:
    href = qc.qprop_hhg_ref(ref)
    gx, gy, path, note = qc.load_gpu_hhg(run_dir, href["T"], href["ncut"])
    qc.assert_finite(gy, "HASTA HHG spectrum")
    full_res = qc.compare_curve(href["x"], href["y"], gx, gy, log=True)

    run_config = _read_json(run_dir / "propagation" / "run_config.json") or {}
    band = hhg_band_from_config(run_config)
    xq, r, full = full_res["ref_x"], full_res["ref_y"], full_res["gpu_interp_full"]
    mask = (xq > band["band_lo_au"]) & (xq < band["band_hi_au"])
    if not mask.any():
        raise ValueError("HHG headline band excludes the entire comparison domain")
    headline = _masked_metrics(full[mask], r[mask])

    return {
        "status": "COMPARED",
        "observable": "harmonic power spectrum |HHG(omega)|^2",
        "gpu_source": str(path), "note": note,
        "band": band,
        "headline": headline,
        "headline_note": (
            f"Headline rel_l2/shape are computed ONLY over {band['band_lo_au']:.6g} < omega < "
            f"{band['band_hi_au']:.6g} a.u. (2*omega0 to Ip+3.17*Up), by explicit user decision. "
            "The fundamental and everything below 2*omega0 is excluded from this number -- never "
            "silently dropped, it is reported separately below."
        ),
        "full_range_context": {
            "rel_l2": full_res["rel_l2"], "rel_l2_percent": full_res["rel_l2"] * 100.0,
            "rel_l2_shape": full_res["rel_l2_shape"], "rel_l2_shape_percent": full_res["rel_l2_shape"] * 100.0,
            "max_rel_error": full_res["max_rel_error"],
            "note": "Unrestricted full-domain comparison, NOT the headline metric; shown only for "
                    "context. Dominated by fundamental leakage just above omega0.",
        },
        "excluded_below_au": [float(xq.min()), band["band_lo_au"]],
        "excluded_above_au": [band["band_hi_au"], float(xq.max())],
        "_plot": {"kind": "hhg", "ref_x": xq, "ref_y": r, "gpu_interp_full": full, "band": band},
    }


def plot_parity_pmd(case: str, payload: dict, out_dir: Path) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    res = payload["res"]
    radial, angular = res["ref_k"], res["ref_phi"]

    def edges(axis):
        mid = (axis[:-1] + axis[1:]) / 2
        return np.r_[axis[0] - (mid[0] - axis[0]), mid, axis[-1] + (axis[-1] - mid[-1])]

    ke, ae = edges(radial), edges(angular)
    ke[0] = max(0, ke[0])
    if case == "longwave":
        ae[0], ae[-1] = 0, np.pi
    kk, pp = np.meshgrid(ke, ae, indexing="ij")
    x, y = kk * np.cos(pp), kk * np.sin(pp)
    gi, zq = res["gpu_interp_full"], res["ref_z"]
    vmax = max(np.nanmax(zq), np.nanmax(gi))
    norm = LogNorm(max(vmax * 1e-4, 1e-300), vmax) if vmax > 0 else None
    gpu_label = "HASTA parity (interp)" if res.get("interpolated") else "HASTA parity"

    fig, axs = plt.subplots(1, 3, figsize=(15, 5), constrained_layout=True)
    for ax, z, t in [(axs[0], zq, "Qprop (ref)"), (axs[1], gi, gpu_label)]:
        pc = ax.pcolormesh(x, y, z + 1e-300, norm=norm, cmap="viridis", shading="auto", rasterized=True)
        ax.set_title(t)
        ax.set_aspect("equal")
        ax.set_xlabel(r"$k_z$" if case == "longwave" else r"$k_x$")
    axs[0].set_ylabel(r"$k_\perp$" if case == "longwave" else r"$k_y$")
    fig.colorbar(pc, ax=axs[:2], shrink=0.85, label=r"$k|a(\mathbf{k})|^2$")
    diff = np.abs(gi - zq)
    pcd = axs[2].pcolormesh(x, y, diff, cmap="viridis", shading="auto", rasterized=True)
    axs[2].set_title("|HASTA parity - Qprop|")
    axs[2].set_aspect("equal")
    fig.colorbar(pcd, ax=axs[2], shrink=0.85, label="abs. diff.")
    fig.suptitle(f"{case}: parity PMD, HASTA vs Qprop (rel_l2={res['rel_l2'] * 100:.2f}%)")
    out_dir.mkdir(parents=True, exist_ok=True)
    png, pdf = out_dir / f"{case}_parity_vs_qprop.png", out_dir / f"{case}_parity_vs_qprop.pdf"
    fig.savefig(png, dpi=180)
    fig.savefig(pdf)
    plt.close(fig)
    return {"png": str(png), "pdf": str(pdf)}


def plot_hhg(case: str, curves: dict, band: dict, out_dir: Path) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"Qprop (native)": "k", "parity": "C3", "production": "C0", "reference": "C1"}
    fig, ax = plt.subplots(figsize=(9, 5.2))
    xmax = 0.0
    for label, (x, y) in curves.items():
        ax.semilogy(x, np.clip(y, 1e-300, None), lw=1.3, color=colors.get(label, "C2"), label=label)
        xmax = max(xmax, float(np.max(x)))
    ax.axvspan(0.0, band["band_lo_au"], color="0.85", alpha=0.6, label="excluded from headline statistics")
    if band["band_hi_au"] < xmax:
        ax.axvspan(band["band_hi_au"], xmax, color="0.85", alpha=0.6)
    ax.axvline(band["band_lo_au"], color="0.4", ls="--", lw=0.8)
    ax.axvline(band["band_hi_au"], color="0.4", ls="--", lw=0.8)
    ax.set_xlabel("omega (a.u.)")
    ax.set_ylabel(r"$|HHG(\omega)|^2$ (arb.)")
    ax.set_title(f"{case}: harmonic spectrum; headline band "
                 f"{band['band_lo_au']:.4g}-{band['band_hi_au']:.4g} a.u. shown unshaded")
    ax.legend(fontsize=8)
    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    png, pdf = out_dir / f"{case}_hhg_spectrum.png", out_dir / f"{case}_hhg_spectrum.pdf"
    fig.savefig(png, dpi=170)
    fig.savefig(pdf)
    plt.close(fig)
    return {"png": str(png), "pdf": str(pdf)}


# ─────────────────────── production/parity vs reference (HASTA-internal) ─────
# compare_production_reference reuses accuracy_compare.compare_accuracy
# unchanged when a run's bare t-SURFF artifact exists: production (truncated
# potential + i-SURFV correction, high-accuracy settings) vs reference
# (full-Coulomb i-SURFC, large propagation). Already produces momentum-map
# and signed full/low-k cut plots with a NaN gap below the shared k-grid
# floor, PNG+PDF+NPZ, and per-artifact sha256 -- no reimplementation needed.
#
# pairwise_full_lowk/compare_corrected_vs_coulomb are the lighter, generic
# fallback used whenever a run's bare-stage array was not preserved (the
# current longwave/hhg linear CLI layout keeps only the corrected pmd, not
# a bare-t-SURFF snapshot): they need only the corrected/candidate PMD, not
# bare t-SURFF, so parity_vs_reference and a graceful production_vs_reference
# fallback both work even when compare_accuracy cannot run.

def compare_production_reference(case: str, production_dir: Path, reference_dir: Path,
                                  report_dir: Path, low_k_max: float, no_plots: bool) -> dict:
    return ac.compare_accuracy(production_dir, reference_dir, report_dir, low_k_max=low_k_max, no_plots=no_plots)


def pairwise_full_lowk(candidate_k, candidate_angle, candidate_map, periodic,
                        reference_k, reference_angle, reference_map, low_k_max: float | None) -> dict:
    """Full-domain + low-k + headline (k>ac.HEADLINE_K_MIN_AU, the primary
    production/reference number) rel_l2/shape/max-error, interpolating the
    candidate onto the named reference's own grid (qc.compare_map), always
    normalizing by the reference regardless of which side has more points."""
    res = qc.compare_map(reference_k, reference_angle, reference_map,
                          candidate_map, candidate_k, candidate_angle, periodic=periodic)
    full, refz = res["gpu_interp_full"], res["ref_z"]
    mask = np.isfinite(full)
    out = {
        "raw": {"rel_l2": res["rel_l2"], "rel_l2_percent": res["rel_l2"] * 100.0,
                "rel_l2_shape": res["rel_l2_shape"], "max_rel_error": res["max_rel_error"],
                "n_points": res["n_points"]},
        "low_k": None,
        "headline": None,
        "grid": {"coverage": res["coverage"], "interpolated": res["interpolated"],
                 "domain": res["domain"], "ref_domain": res["ref_domain"]},
    }
    if low_k_max is not None:
        kmask = reference_k <= low_k_max
        lowk_mask = mask & kmask[:, None]
        if kmask.any() and lowk_mask.any():
            lowk = _masked_metrics(full[lowk_mask], refz[lowk_mask])
            out["low_k"] = {
                "low_k_max": low_k_max, **lowk,
                "coverage": float(lowk_mask.sum() / max(1, kmask.sum() * reference_angle.size)),
            }
    head_kmask = reference_k > ac.HEADLINE_K_MIN_AU
    head_mask = mask & head_kmask[:, None]
    if head_kmask.any() and head_mask.any():
        headline = _masked_metrics(full[head_mask], refz[head_mask])
        out["headline"] = {
            "k_min_au": ac.HEADLINE_K_MIN_AU, **headline,
            "coverage": float(head_mask.sum() / max(1, head_kmask.sum() * reference_angle.size)),
        }
    else:
        out["headline_reason"] = (
            f"reference k-grid entirely <= {ac.HEADLINE_K_MIN_AU} a.u." if not head_kmask.any()
            else f"no finite overlap with k>{ac.HEADLINE_K_MIN_AU} a.u."
        )
    return out


def _load_corrected_generic(run_dir: Path, case: str, angle: str):
    """Best-effort corrected-PMD loader: try accuracy_compare's strict
    (k,theta,phi) Stage loader first (gives periodic/geometry metadata for
    free), and fall back to qprop_compare's generic (k,angle) loader -- the
    one already proven to work across every historical naming/axes
    convention, including longwave's legacy-shaped 2-D layout -- when the
    strict loader's specific candidate paths don't match this run."""
    try:
        stage = ac.load_corrected_isurfv(run_dir)
        m, a, per, _geom = ac.as_2d(stage)
        return stage.k, a, m, per
    except FileNotFoundError:
        z, k, a, _path = qc.load_gpu_pmd(run_dir, angle=angle)
        return k, a, z, (angle == "phi")


def compare_corrected_vs_coulomb(candidate_dir: Path, reference_dir: Path, case: str, angle: str,
                                  low_k_max: float | None, candidate_label: str) -> dict:
    """Generic full+low_k comparison of any surface-type run's corrected PMD
    against a reference's full-Coulomb i-SURFC PMD. Needs only the corrected
    observable, never bare t-SURFF."""
    cand_k, cand_angle, cand_map, cand_periodic = _load_corrected_generic(candidate_dir, case, angle)
    ref_stage = ac.load_coulomb_isurfc(reference_dir)
    ref_map, ref_angle, ref_periodic, _geom = ac.as_2d(ref_stage)
    metrics = pairwise_full_lowk(cand_k, cand_angle, cand_map, cand_periodic,
                                  ref_stage.k, ref_angle, ref_map, low_k_max)
    return {
        "status": "COMPARED", "candidate": candidate_label,
        "reference": "reference (full-Coulomb i-SURFC)",
        "note": "Generic corrected-PMD-only comparison (no bare t-SURFF required); different Hamiltonians "
                "(truncated vs full-Coulomb) by construction -- descriptive, not a matched-Hamiltonian bound.",
        **metrics,
    }


def compare_qprop_vs_reference(case: str, reference_dir: Path, references_dir: Path, angle: str) -> dict:
    """Optional, informational-only: Qprop's truncated-potential reference
    vs HASTA's full-Coulomb large-reference run. Different Hamiltonians by
    construction (Qprop uses a truncated cutoff_Rco potential); never a
    matched-Hamiltonian accuracy verdict."""
    stage = ac.load_coulomb_isurfc(reference_dir)
    map2d, ang, periodic, geom = ac.as_2d(stage)
    ref = qc.load_reference(references_dir, case)
    res = qc.compare_map(ref["k"], ref[angle], ref["z"], map2d, stage.k, ang, periodic=(angle == "phi"))
    return {
        "status": "COMPARED",
        "note": ("INFORMATIONAL ONLY: Qprop's reference uses a truncated potential (cutoff_Rco) while "
                 "the HASTA reference run is full-Coulomb i-SURFC on an untruncated tail -- these are "
                 "DIFFERENT Hamiltonians by construction. This is a descriptive difference, never a "
                 "matched-Hamiltonian accuracy error, pass/fail, or convergence signal."),
        "geometry": geom,
        "rel_l2": res["rel_l2"], "rel_l2_percent": res["rel_l2"] * 100.0,
        "rel_l2_shape": res["rel_l2_shape"], "max_rel_error": res["max_rel_error"],
        "coverage": res["coverage"], "domain": res["domain"], "ref_domain": res["ref_domain"],
        "interpolated": res["interpolated"],
    }


# ─────────────────── four-source combined maps + signed cuts ─────────────────
# Qprop native reference, parity, production, reference on one figure/cut,
# exactly matching the manuscript's convention. Every source is loaded
# independently and wrapped so a missing/incompatible source is disclosed
# and omitted, never fabricated; longwave's forward/backward (theta) cut
# is the same code path as the periodic (phi) cases, just non-periodic.

def _plot_four_source(case: str, loaded: dict, periodic: bool, low_k_max: float | None, out_dir: Path) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    names = list(loaded.keys())

    def edges(axis):
        if axis.size == 1:
            return np.array([axis[0] - 0.5, axis[0] + 0.5])
        mid = (axis[:-1] + axis[1:]) / 2
        return np.r_[axis[0] - (mid[0] - axis[0]), mid, axis[-1] + (axis[-1] - mid[-1])]

    def xy(k, a):
        ke, ae = edges(k), edges(a)
        ke[0] = max(0.0, ke[0])
        if not periodic:
            ae[0], ae[-1] = 0.0, np.pi
        kk, aa = np.meshgrid(ke, ae, indexing="ij")
        return kk * np.cos(aa), kk * np.sin(aa)

    vmax = max(np.nanmax(z) for _, _, z, _ in loaded.values())
    norm = LogNorm(max(vmax * 1e-6, 1e-300), vmax)
    fig, axs = plt.subplots(1, len(names), figsize=(5 * len(names), 5), constrained_layout=True)
    axs = np.atleast_1d(axs)
    for ax, name in zip(axs, names):
        k, a, z, _ = loaded[name]
        x, y = xy(k, a)
        pc = ax.pcolormesh(x, y, np.maximum(z, norm.vmin), norm=norm, cmap="viridis", shading="flat", rasterized=True)
        ax.set(title=name, aspect="equal", xlabel=r"$k_x$" if periodic else r"$k_z$")
    axs[0].set_ylabel(r"$k_y$" if periodic else r"$k_\perp$")
    fig.colorbar(pc, ax=list(axs), shrink=0.85, label=r"$k|a|^2$ (common absolute scale)")
    fig.suptitle(f"{case}: four-source momentum maps (Qprop native, parity, production, reference)")
    maps_png, maps_pdf = out_dir / f"{case}_four_source_maps.png", out_dir / f"{case}_four_source_maps.pdf"
    fig.savefig(maps_png, dpi=170)
    fig.savefig(maps_pdf)
    plt.close(fig)

    cuts = {name: ac.signed_cut(z, k, a, per) for name, (k, a, z, per) in loaded.items()}
    positive_min = max(float(k[k > 0].min()) for k, _, _, _ in loaded.values())
    common_max = min(float(k.max()) for k, _, _, _ in loaded.values())
    colors = {"Qprop (native)": "k", "parity": "C3", "production": "C0", "reference": "C1"}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    for col, ax in enumerate(axes):
        upper = common_max if col == 0 else min(low_k_max, common_max) if low_k_max else common_max
        for name, cut in cuts.items():
            visible = (np.abs(cut["k"]) >= positive_min) & (np.abs(cut["k"]) <= upper)
            values = np.where(visible & (cut["v"] > 0), cut["v"], np.nan)
            ax.semilogy(cut["k"], values, color=colors.get(name, "C2"), lw=1.3, label=name)
        ax.grid(alpha=0.3, which="both")
        ax.set_xlim(-upper, upper)
        ax.set_xlabel(r"$k_x$ (a.u.), $k_y=0$" if periodic else r"$k_z$ (a.u.), $k_\perp=0$ (forward/backward)")
        ax.set_ylabel(r"$dP/(dE\,d\Omega)$")
        ax.set_title("Full range" if col == 0 else f"Low momentum: |k|<={upper:g}")
    axes[0].legend(fontsize=8)
    fig.suptitle(f"{case}: four-source signed cuts; common domain {positive_min:g} <= |k| <= {common_max:g} a.u.")
    cuts_png, cuts_pdf = out_dir / f"{case}_four_source_cuts.png", out_dir / f"{case}_four_source_cuts.pdf"
    fig.savefig(cuts_png, dpi=170)
    fig.savefig(cuts_pdf)
    plt.close(fig)
    cuts_npz = out_dir / f"{case}_four_source_cuts.npz"
    payload = {}
    for name, cut in cuts.items():
        safe = name.replace(" ", "_").replace("(", "").replace(")", "")
        payload[f"{safe}_k"], payload[f"{safe}_v"] = cut["k"], cut["v"]
    np.savez(cuts_npz, **payload)

    return {"momentum_maps_png": str(maps_png), "momentum_maps_pdf": str(maps_pdf),
            "cuts_png": str(cuts_png), "cuts_pdf": str(cuts_pdf), "cuts_npz": str(cuts_npz),
            "cut_domain": [positive_min, common_max]}


def four_source_comparison(case: str, angle: str, low_k_max: float | None,
                            parity_dir: Path | None, production_dir: Path | None,
                            reference_dir: Path | None, out_dir: Path, no_plots: bool) -> dict:
    periodic = (angle == "phi")
    qprop_ref = qc.load_reference(REFERENCES_DIR, case)
    loaded = {"Qprop (native)": (qprop_ref["k"], qprop_ref[angle], qprop_ref["z"], periodic)}
    skipped: dict = {}

    for name, run_dir in (("parity", parity_dir), ("production", production_dir)):
        if run_dir is None:
            skipped[name] = "run not RAN/AVAILABLE"
            continue
        try:
            loaded[name] = _load_corrected_generic(run_dir, case, angle)
        except Exception as exc:
            skipped[name] = f"{type(exc).__name__}: {exc}"

    if reference_dir is None:
        skipped["reference"] = "run not RAN/AVAILABLE"
    else:
        try:
            stage = ac.load_coulomb_isurfc(reference_dir)
            m, a, per, _geom = ac.as_2d(stage)
            loaded["reference"] = (stage.k, a, m, per)
        except Exception as exc:
            skipped["reference"] = f"{type(exc).__name__}: {exc}"

    if len(loaded) < 2:
        return {"status": "NOT_AVAILABLE",
                "reason": "fewer than two of the four sources (Qprop native, parity, production, "
                          "reference) could be loaded", "skipped": skipped}

    ref_name = next(p for p in ("reference", "production", "Qprop (native)", "parity") if p in loaded)
    ref_k, ref_a, ref_z, _ = loaded[ref_name]

    metrics = {}
    for name, (k, a, z, per) in loaded.items():
        if name == ref_name:
            continue
        metrics[f"{name}_vs_{ref_name}"] = pairwise_full_lowk(k, a, z, per, ref_k, ref_a, ref_z, low_k_max)

    result = {"status": "COMPARED", "reference_grid": ref_name, "sources_loaded": list(loaded.keys()),
              "sources_skipped": skipped, "metrics": metrics}
    if not no_plots:
        try:
            result["plots"] = _plot_four_source(case, loaded, periodic, low_k_max, out_dir)
        except Exception as exc:
            result["plot_error"] = f"{type(exc).__name__}: {exc}"
    return result


# ─────────────────────────── per-case orchestration ───────────────────────────

def process_case(case: str, case_entry: dict, report_dir: Path, no_plots: bool) -> dict:
    case_dir = report_dir / case
    case_dir.mkdir(parents=True, exist_ok=True)
    runs = case_entry.get("runs", {})
    observable = case_entry.get("observable", OBSERVABLE_BY_CASE.get(case))
    diagnostics: dict = {"runs": {}}

    def _available(role_key: str) -> Path | None:
        run = runs.get(role_key)
        if not run or run.get("status") not in RUN_STATUS_OK:
            return None
        output_dir = Path(run["output"])
        if not output_dir.is_dir():
            return None
        return output_dir

    for role, run in runs.items():
        role_diag: dict = {}
        status = run.get("status")
        if status not in RUN_STATUS_OK:
            role_diag["skipped_reason"] = run.get("error") or f"status={status}: no output to inspect"
            diagnostics["runs"][role] = role_diag
            continue
        output_dir = Path(run["output"])
        if not output_dir.is_dir():
            role_diag["skipped_reason"] = f"status={status} but output dir does not exist on disk: {output_dir}"
            diagnostics["runs"][role] = role_diag
            continue

        layout = discover_run(output_dir)
        role_diag["config"] = run_config_summary(layout)
        role_diag["timing"] = timing_summary(layout)
        role_diag["provenance"] = provenance_summary(output_dir, layout, run.get("deck"))
        if run.get("run_metadata"):
            role_diag["provenance"]["run_metadata"] = run["run_metadata"]

        bicg = bicgstab_iteration_stats(layout)
        if bicg.get("available") and not no_plots:
            bicg["plot"] = plot_bicgstab(case, role, layout, bicg, case_dir / "bicgstab")
        role_diag["bicgstab"] = bicg

        run_config = _read_json(layout["files"].get("propagation_run_config"))
        if run_config:
            field = load_authentic_field(layout) or reconstruct_field(run_config)
            if field.get("available") and not no_plots:
                field["plot"] = plot_field(case, role, field, case_dir / "fields")
            role_diag["field"] = {k: v for k, v in field.items() if k not in ("t", "components")}
        else:
            role_diag["field"] = {"available": False, "reason": "no propagation/run_config.json found"}

        diagnostics["runs"][role] = role_diag

    comparisons: dict = {}

    parity_dir = _available("parity")
    if parity_dir is not None:
        try:
            res = compare_parity(case, parity_dir, REFERENCES_DIR)
            plot_payload = res.pop("_plot", None)
            if plot_payload is not None and not no_plots:
                if observable == "hhg":
                    curves = {
                        "Qprop (native)": (plot_payload["ref_x"], plot_payload["ref_y"]),
                        "parity": (plot_payload["ref_x"], plot_payload["gpu_interp_full"]),
                    }
                    res["plot"] = plot_hhg(case, curves, plot_payload["band"], case_dir)
                else:
                    res["plot"] = plot_parity_pmd(case, plot_payload, case_dir)
            comparisons["parity_vs_qprop"] = res
        except Exception as exc:
            comparisons["parity_vs_qprop"] = {"status": "FAILED", "reason": f"{type(exc).__name__}: {exc}"}
    else:
        run = runs.get("parity")
        comparisons["parity_vs_qprop"] = {
            "status": "NOT_AVAILABLE",
            "reason": (run.get("error") if run else "no 'parity' role defined for this case")
                      or f"status={run.get('status') if run else None}",
        }

    if observable == "pmd":
        angle = ANGLE_BY_CASE[case]
        production_dir, reference_dir = _available("production"), _available("reference")
        low_k_max = case_entry.get("low_k_max")

        if production_dir is not None and reference_dir is not None and low_k_max is not None:
            try:
                comparisons["production_vs_reference"] = compare_production_reference(
                    case, production_dir, reference_dir, case_dir / "production_vs_reference",
                    low_k_max=low_k_max, no_plots=no_plots)
            except FileNotFoundError as exc:
                try:
                    fallback = compare_corrected_vs_coulomb(
                        production_dir, reference_dir, case, angle, low_k_max, "production (corrected i-SURFV)")
                    fallback["fallback_reason"] = (
                        f"Full bare/corrected/Coulomb comparison unavailable ({exc}); used the lighter "
                        "corrected-PMD-only comparison instead so a real observable is still reported, "
                        "not a fabricated FAILED.")
                    comparisons["production_vs_reference"] = fallback
                except Exception as exc2:
                    comparisons["production_vs_reference"] = {"status": "FAILED", "reason": f"{type(exc2).__name__}: {exc2}"}
            except Exception as exc:
                comparisons["production_vs_reference"] = {"status": "FAILED", "reason": f"{type(exc).__name__}: {exc}"}
        else:
            reasons = []
            if production_dir is None:
                run = runs.get("production")
                reasons.append(f"production: {run.get('status') if run else 'not defined for this case'}")
            if reference_dir is None:
                run = runs.get("reference")
                reasons.append(f"reference: {run.get('status') if run else 'not defined for this case'}")
            if low_k_max is None:
                reasons.append("low_k_max not present in campaign.toml for this case")
            comparisons["production_vs_reference"] = {"status": "NOT_AVAILABLE", "reason": "; ".join(reasons)}

        if parity_dir is not None and reference_dir is not None:
            try:
                comparisons["parity_vs_reference"] = compare_corrected_vs_coulomb(
                    parity_dir, reference_dir, case, angle, low_k_max, "parity (corrected i-SURFV)")
            except Exception as exc:
                comparisons["parity_vs_reference"] = {"status": "FAILED", "reason": f"{type(exc).__name__}: {exc}"}
        else:
            reasons = []
            if parity_dir is None:
                reasons.append("parity: not RAN/AVAILABLE")
            if reference_dir is None:
                reasons.append("reference: not RAN/AVAILABLE")
            comparisons["parity_vs_reference"] = {"status": "NOT_AVAILABLE", "reason": "; ".join(reasons)}

        if reference_dir is not None:
            try:
                comparisons["qprop_vs_reference"] = compare_qprop_vs_reference(case, reference_dir, REFERENCES_DIR, angle)
            except Exception as exc:
                comparisons["qprop_vs_reference"] = {"status": "FAILED", "reason": f"{type(exc).__name__}: {exc}"}
        else:
            comparisons["qprop_vs_reference"] = {"status": "NOT_AVAILABLE", "reason": "reference run not RAN/AVAILABLE"}

        try:
            comparisons["four_source"] = four_source_comparison(
                case, angle, low_k_max, parity_dir, production_dir, reference_dir, case_dir, no_plots)
        except Exception as exc:
            comparisons["four_source"] = {"status": "FAILED", "reason": f"{type(exc).__name__}: {exc}"}
    else:
        comparisons["production_vs_reference"] = {
            "status": "NOT_APPLICABLE",
            "reason": "HHG is parity-only by explicit user decision: no production/reference role exists "
                      "for this case at all (not merely unrun). The only HHG comparison is parity_vs_qprop above.",
        }
        comparisons["parity_vs_reference"] = {"status": "NOT_APPLICABLE", "reason": "same as production_vs_reference"}
        comparisons["qprop_vs_reference"] = {"status": "NOT_APPLICABLE", "reason": "same as production_vs_reference"}
        comparisons["four_source"] = {"status": "NOT_APPLICABLE", "reason": "same as production_vs_reference"}

    diagnostics["comparisons"] = comparisons
    return diagnostics


def _collect_plots(diag: dict) -> list[str]:
    plots: list[str] = []
    for role_diag in diag.get("runs", {}).values():
        for key in ("field", "bicgstab"):
            p = (role_diag.get(key) or {}).get("plot")
            if p:
                plots.extend([p.get("png"), p.get("pdf")])
    for comp in diag.get("comparisons", {}).values():
        if not isinstance(comp, dict):
            continue
        p = comp.get("plot")
        if p:
            plots.extend([p.get("png"), p.get("pdf")])
        nested_plots = comp.get("plots")
        if isinstance(nested_plots, dict):
            plots.extend(v for v in nested_plots.values() if isinstance(v, str))
        artifacts = comp.get("artifacts")
        if isinstance(artifacts, dict):
            for v in artifacts.values():
                if isinstance(v, str) and v.endswith((".png", ".pdf", ".npz", ".json")):
                    plots.append(v)
    return [p for p in plots if p]


# ─────────────────────────── cross-case performance ────────────────────────────

def _nchannels(polarisation: str | None, lmax: int | None) -> int | None:
    """Total coupled (l,m) channel count, matching 03_methods.tex/
    04_validation.tex's Nlm convention: elliptical/circular fields mix
    Delta m=+-1 and populate the full (lmax+1)^2-channel manifold; linear
    fields conserve m, so only the single m=0 sector of lmax+1 channels is
    ever populated."""
    if lmax is None:
        return None
    if polarisation == "elliptical":
        return (lmax + 1) ** 2
    return lmax + 1


def plot_performance(rows: list[dict], report_dir: Path) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sized = [r for r in rows if r.get("size_S") is not None]
    if not sized:
        return None
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    for r in sized:
        ax.loglog(r["size_S"], r["per_step_ms"], "o", color="C0")
        ax.annotate(f"{r['case']} ({r['role']})", (r["size_S"], r["per_step_ms"]),
                    fontsize=7, textcoords="offset points", xytext=(5, 3))
    ax.set_xlabel(r"problem size $S = N_r \times N_{\ell m}$")
    ax.set_ylabel("ms / propagation step")
    ax.set_title("Per-step propagation cost vs. problem size (single GPU, no fitted trend)")
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    out_dir = report_dir / "performance"
    out_dir.mkdir(parents=True, exist_ok=True)
    png, pdf = out_dir / "per_step_scaling.png", out_dir / "per_step_scaling.pdf"
    fig.savefig(png, dpi=170)
    fig.savefig(pdf)
    plt.close(fig)
    return {"png": str(png), "pdf": str(pdf)}


def build_performance_summary(report: dict, report_dir: Path, no_plots: bool) -> dict:
    rows = []
    for case, entry in report.get("cases", {}).items():
        for role, role_diag in entry.get("_diagnostics", {}).get("runs", {}).items():
            timing = role_diag.get("timing")
            if not timing or timing.get("per_step_ms") is None:
                continue
            cfg = role_diag.get("config") or {}
            nch = _nchannels(cfg.get("polarisation"), timing.get("lmax"))
            Nr = timing.get("Nr")
            size_S = (Nr * nch) if (Nr is not None and nch is not None) else None
            rows.append({
                "case": case, "role": role, "per_step_ms": timing["per_step_ms"],
                "n_steps": timing.get("n_steps"), "dt_au": timing.get("dt_au"),
                "lmax": timing.get("lmax"), "Nr": Nr, "polarisation": cfg.get("polarisation"),
                "Nlm": nch, "size_S": size_S,
            })
    plot = plot_performance(rows, report_dir) if (rows and not no_plots) else None
    return {
        "rows": rows, "plot": plot,
        "note": "ms/step = propagation wall_time_s / n_steps * 1000, read from each run's own "
                "propagation/timing.json. size_S = Nr * Nlm, with Nlm = (lmax+1)^2 for the elliptical "
                "cases (full Delta m=+-1 channel manifold) and lmax+1 for linear m=0 cases (03_methods.tex/"
                "04_validation.tex convention). This is a single-GPU scaling snapshot (report['hardware']), "
                "not a controlled scaling experiment and not a cross-GPU comparison; no trend line is fitted.",
    }


def certification_statement(report: dict) -> dict:
    return {
        "policy": "This report NEVER emits an automated PASS/FAIL or 'converged' verdict. Each case's "
                  "reference_status below is copied verbatim from campaign.toml -- a fixed design "
                  "decision, not a measured certification -- and no arbitrary tolerance gate is applied "
                  "anywhere in this module.",
        "per_case_reference_status": {
            case: entry.get("reference_status") for case, entry in report.get("cases", {}).items()
        },
        "per_case_design_notes": {
            case: entry.get("design_notes") for case, entry in report.get("cases", {}).items()
        },
    }


# ─────────────────────────── report writers ───────────────────────────────────

def write_report_json(report: dict, report_dir: Path) -> Path:
    path = report_dir / "report.json"
    path.write_text(json.dumps(report, indent=2, sort_keys=False) + "\n")
    return path


def _headline_domain_label(value: dict) -> str:
    """Identifies the exact domain a comparison's headline number was computed
    over: the k>HEADLINE_K_MIN_AU momentum band for production/reference PMD
    comparisons, or the frequency band for HHG. Never inferred from context;
    read directly off the recorded values."""
    headline = value.get("headline") or {}
    if "k_min_au" in headline:
        return f"k>{headline['k_min_au']:g} a.u."
    if value.get("band"):
        band = value["band"]
        return f"{band['band_lo_au']:.4g}<omega<{band['band_hi_au']:.4g} a.u."
    if value.get("headline_reason"):
        return f"NO DATA: {value['headline_reason']}"
    return "n/a"


def _pvr_shape(pvr: dict):
    """(headline_rel_l2, raw_rel_l2, low_k_rel_l2, low_k_max, headline_k_min_au) from
    EITHER compare_accuracy's rich shape (comparisons.corrected_isurfv_vs_isurfc) or
    the lighter compare_corrected_vs_coulomb fallback shape (headline/raw/low_k
    directly), so callers never need to know which path produced a given COMPARED
    result. headline_rel_l2 is None (real no-data, never a fabricated zero) when the
    k>HEADLINE_K_MIN_AU band had no finite overlap with the reference grid."""
    value = pvr.get("comparisons", {}).get("corrected_isurfv_vs_isurfc", pvr)
    if "raw" not in value:
        return None, None, None, None, None
    headline = value.get("headline") or {}
    low_k = value.get("low_k") or {}
    return (headline.get("rel_l2"), value["raw"]["rel_l2"], low_k.get("rel_l2"),
            low_k.get("low_k_max"), headline.get("k_min_au"))


def write_report_md(report: dict, output_path: Path) -> Path:
    """Render recorded values without interpretation or artifact dependencies."""
    if report.get("schema_version") != 1 or not isinstance(report.get("cases"), dict):
        raise ValueError("expected a schema_version=1 campaign report with cases")
    cases = report["cases"]
    runs = [(case, role, run, entry.get("_diagnostics", {}).get("runs", {}).get(role, {}))
            for case, entry in cases.items() for role, run in entry.get("runs", {}).items()]
    prov = report.get("provenance") or {}
    date = prov.get("generated_at")
    lines = ["# HASTA validation", ""]

    def table(title, headers, rows):
        lines.extend([f"## {title}", "", _md_table(headers, rows), ""])

    table("Summary", ["Field", "Value"], [
        ["Date (UTC)", date.split("T")[0] if date else "n/a"], ["Tests", len(runs)]])
    hw = report.get("hardware") or {}
    gpu = hw.get("gpu") or {}
    table("Hardware and software", ["Field", "Value"], [
        ["Hardware scope", hw.get("scope")], ["GPU", gpu.get("model")],
        ["CPU", hw.get("cpu")], ["Platform", hw.get("platform")],
        ["Driver", gpu.get("driver_version")], ["Python", hw.get("python_version")],
        ["CuPy", hw.get("cupy_version")], ["CUDA runtime version", hw.get("cuda_runtime_version")],
        ["CUDA compiler", (hw.get("cuda_compiler") or {}).get("version_output")],
        *[[k, v] for k, v in (hw.get("thread_environment") or {}).items()]])
    table("Timings", ["Case", "Role", "Execution GPU", "Status", "Wall (s)", "Ground (s)",
                       "Propagation (s)", "Extraction (s)", "Steps", "ms/step"], [
        [case, role,
         ((run.get("run_metadata") or {}).get("execution", {}).get("hardware")
          or (hw if hw.get("scope") == "execution_host" else {})).get("gpu", {}).get("model"),
         run.get("status"), _fmt(run.get("wall_seconds"), 8),
         *[_fmt((diag.get("timing") or {}).get(k), 8) for k in (
             "ground_wall_s", "propagation_wall_s", "extraction_wall_s_total", "n_steps", "per_step_ms")]]
        for case, role, run, diag in runs])
    config_keys = ("Nr", "rmax", "lmax", "dt", "propagation_precision", "bicgstab_tol", "bicgstab_tol_effective",
                   "cutoff_Rco", "R_im", "W_im")
    table("Numerical settings (a.u.)", ["Case", "Role", *config_keys], [
        [case, role, *[(diag.get("config") or {}).get(k) for k in config_keys]]
        for case, role, _, diag in runs])
    field_keys = ("polarisation", "omega0_au", "E0_au", "Ndur", "cep", "ellipticity", "helicity", "laser2")
    table("Field settings (a.u.)", ["Case", "Role", *field_keys], [
        [case, role, *[(diag.get("config") or {}).get(k) for k in field_keys]]
        for case, role, _, diag in runs])
    solver_keys = ("median", "p95", "max", "failures", "restarts", "eager_fallback_steps")
    table("BiCGSTAB", ["Case", "Role", *solver_keys], [
        [case, role, *[(diag.get("bicgstab") or {}).get(k) for k in solver_keys]]
        for case, role, _, diag in runs])

    metrics = []
    bands = []
    for case, entry in cases.items():
        comps = entry.get("comparisons") or {}
        for key in ("parity_vs_qprop", "production_vs_reference", "parity_vs_reference", "qprop_vs_reference"):
            comp = comps.get(key)
            if comp is None or comp.get("status") == "NOT_APPLICABLE":
                continue
            value = comp.get("comparisons", {}).get("corrected_isurfv_vs_isurfc", comp)
            headline = (value["headline"] or {}) if "headline" in value else value.get("raw", value)
            raw = value.get("raw") or value.get("full_range_context") or value
            low = value.get("low_k") or {}
            grid = value.get("grid") or value
            metrics.append([case, key, comp.get("status"),
                            *[_fmt(headline.get(k), 8) for k in ("rel_l2", "rel_l2_shape", "max_rel_error")],
                            _headline_domain_label(value),
                            _fmt(raw.get("rel_l2"), 8),
                            _fmt(low.get("rel_l2"), 8), low.get("low_k_max", comp.get("low_k_max")),
                            grid.get("coverage"), grid.get("domain")])
            if value.get("band"):
                band = value["band"]
                bands.append([case, *[band.get(k) for k in (
                    "band_lo_au", "band_hi_au", "omega0_au", "Ip_au", "Up_au")]])
    table("Comparisons", ["Case", "Comparison", "Status", "rel_l2 (headline)", "rel_l2_shape (headline)",
                          "max_rel_error (headline)", "Headline domain", "rel_l2 (raw/full)",
                          "low_k rel_l2", "low_k_max", "Full coverage", "Full domain"], metrics)
    if bands:
        table("HHG band (a.u., exclusive bounds)", ["Case", "Lower", "Upper", "omega0", "Ip", "Up"], bands)
    hashes = [[k, prov[k]] for k in ("source_tree_sha256", "qprop_references_sha256") if prov.get(k)]
    hashes.extend([[f"analysis/{k}", v] for k, v in (prov.get("analysis_source_hashes") or {}).items()])
    table("SHA-256", ["Input", "Digest"], hashes)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines))
    return output_path


def print_summary(report: dict) -> None:
    print("=" * 78)
    print("HASTA fixed five-case validation campaign -- summary")
    print("=" * 78)
    for case, entry in report.get("cases", {}).items():
        print(f"\n[{case}]  observable={entry.get('observable')}  reference_status={entry.get('reference_status')!r}")
        diag = entry.get("_diagnostics", {})
        rows = []
        for role, run in entry.get("runs", {}).items():
            rd = diag.get("runs", {}).get(role, {})
            timing = rd.get("timing") or {}
            rows.append([role, run.get("status"), _fmt(run.get("wall_seconds"), 6),
                         _fmt(timing.get("ground_wall_s"), 6),
                         _fmt(timing.get("propagation_wall_s"), 6),
                         _fmt(timing.get("extraction_wall_s_total"), 6),
                         _fmt(timing.get("per_step_ms"), 5)])
        print(_md_table(["role", "status", "wall_s", "ground_s", "propagation_s", "extraction_s", "ms/step"], rows))
        for role, rd in diag.get("runs", {}).items():
            bicg = rd.get("bicgstab") or {}
            if bicg.get("available"):
                print(f"    {role} BiCGSTAB: median={_fmt(bicg.get('median'))} "
                      f"p95={_fmt(bicg.get('p95'))} max={_fmt(bicg.get('max'))} "
                      f"failures={_fmt(bicg.get('failures'))} restarts={_fmt(bicg.get('restarts'))}")
            else:
                print(f"    {role} BiCGSTAB: unavailable ({bicg.get('reason') or rd.get('skipped_reason')})")
            field = rd.get("field") or {}
            if field.get("available"):
                print(f"    {role} field: peak |A|={_fmt(field.get('peak_A_au'), 6)} au, "
                      f"peak |E|={_fmt(field.get('peak_E_au'), 6)} au ({field.get('source')})")
        comps = diag.get("comparisons", {})
        pvq = comps.get("parity_vs_qprop", {})
        if pvq.get("status") == "COMPARED":
            if case == "hhg":
                h = pvq["headline"]
                print(f"    parity vs Qprop (headline band): rel_l2={_fmt_pct(h['rel_l2'])} "
                      f"shape={_fmt_pct(h['rel_l2_shape'])}")
            else:
                print(f"    parity vs Qprop: rel_l2={_fmt_pct(pvq['rel_l2'])} shape={_fmt_pct(pvq['rel_l2_shape'])}")
        else:
            print(f"    parity vs Qprop: {pvq.get('status')} ({pvq.get('reason')})")
        for key, label in (("production_vs_reference", "production vs reference"),
                           ("parity_vs_reference", "parity vs reference")):
            if entry.get("observable") != "pmd":
                continue
            comp = comps.get(key, {})
            if comp.get("status") == "COMPARED":
                headline, raw, low_k, _lkm, k_min = _pvr_shape(comp)
                metrics = comp.get("comparisons", {}).get("corrected_isurfv_vs_isurfc", comp)
                shape = (metrics.get("raw") or {}).get("rel_l2_shape")
                domain = f"k>{k_min:g}" if k_min is not None else metrics.get("headline_reason", "n/a")
                print(f"    {label}: headline ({domain}) rel_l2={_fmt_pct(headline)}  "
                      f"raw (full) rel_l2={_fmt_pct(raw)} shape={_fmt_pct(shape)}  "
                      f"low_k rel_l2={_fmt_pct(low_k)}"
                      + ("  [corrected-only comparison]" if comp.get("fallback_reason") else ""))
            else:
                print(f"    {label}: {comp.get('status')} ({comp.get('reason')})")
    print("\n" + "=" * 78)
    print("No automated PASS/FAIL or convergence certification is emitted by this report.")
    print("=" * 78)


# ─────────────────────────── public API ───────────────────────────────────────

def _report_generation_host() -> dict:
    """Identifies THIS machine (where campaign_report.py is running), kept
    distinct from the execution hardware the runner recorded in
    report['hardware'] -- they are frequently different hosts (e.g. this
    compare-only Mac vs. the GPU box that actually produced the artifacts),
    and conflating them would mislabel the GPU."""
    return {
        "node": platform.node(), "system": platform.system(),
        "machine": platform.machine(), "python": platform.python_version(),
    }


def _analysis_source_hashes() -> dict:
    """sha256 of this report's own generating code (campaign_report.py plus
    the accuracy_compare.py/qprop_compare.py modules it reuses), so a reader
    can tell exactly which version of the comparison logic produced the
    numbers below."""
    hashes = {}
    for name in ("run_validation.py", "campaign_report.py", "accuracy_compare.py", "qprop_compare.py"):
        path = _VALIDATION_DIR / name
        h = _sha256(path)
        if h:
            hashes[name] = h
    return hashes


def build_report(report: dict, report_dir: Path, no_plots: bool = False) -> dict:
    """Enrich `report` (the runtime schema assembled by run_validation.py's
    campaign runner) with per-case comparisons/timings/provenance/field
    diagnostics, write report.json/report.md under report_dir, print a
    terminal summary, and return the enriched dict."""
    report_dir = Path(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    if report.get("schema_version") != 1:
        raise ValueError(f"unsupported report schema_version={report.get('schema_version')!r}; expected 1")

    report["report_generated_at"] = datetime.now(timezone.utc).isoformat()
    report["report_generator"] = {
        "module": "campaign_report.py",
        "policy": "Never fabricates data for a NOT_RUN/FAILED/missing run; never emits an automated "
                  "pass/fail or convergence certification; every metric traces to an on-disk artifact "
                  "and its sha256.",
    }
    report.setdefault("hardware", {})
    report["hardware"]["report_generation_host"] = _report_generation_host()
    report.setdefault("provenance", {})
    report["provenance"]["analysis_source_hashes"] = _analysis_source_hashes()

    for case, entry in report.get("cases", {}).items():
        diag = process_case(case, entry, report_dir, no_plots)
        entry["_diagnostics"] = diag
        entry["comparisons"] = diag["comparisons"]
        entry["plots"] = _collect_plots(diag)

    report["performance"] = build_performance_summary(report, report_dir, no_plots)
    report["not_applicable_inventory"] = NOT_APPLICABLE_FEATURES
    report["certification"] = certification_statement(report)

    report = _native(report)
    write_report_json(report, report_dir)
    write_report_md(report, report_dir / "report.md")
    print_summary(report)
    return report


# ─────────────────────────── cross-GPU comparison CLI ─────────────────────────

def _hardware_label(hw: dict) -> str:
    if not hw:
        return "unknown-hardware"
    return hw.get("gpu_name") or hw.get("device") or json.dumps(hw, sort_keys=True)[:60]


def cross_gpu_report(report_paths: list[Path], output_dir: Path) -> dict:
    """Consume two or more previously-written report.json files (each from a
    real, already-executed campaign on its own hardware) and build a
    per-case/role ms-step scaling comparison. Never invents a second
    hardware's numbers: a case/role missing from one report is simply
    omitted from that report's column."""
    if len(report_paths) < 2:
        raise ValueError("cross-GPU comparison requires at least two report.json paths")
    loaded = []
    for p in report_paths:
        data = json.loads(Path(p).read_text())
        loaded.append({"path": str(p), "hardware": data.get("hardware", {}), "data": data})

    all_cases = sorted(set().union(*(set(r["data"].get("cases", {})) for r in loaded)))
    rows = []
    for case in all_cases:
        for role in ("parity", "production", "reference"):
            point = {"case": case, "role": role}
            have_any = False
            for i, r in enumerate(loaded):
                perf_rows = r["data"].get("performance", {}).get("rows", [])
                match = next((row for row in perf_rows if row["case"] == case and row["role"] == role), None)
                point[f"report{i}_path"] = r["path"]
                point[f"report{i}_hardware"] = _hardware_label(r["hardware"])
                point[f"report{i}_per_step_ms"] = match["per_step_ms"] if match else None
                have_any = have_any or bool(match)
            if have_any:
                rows.append(point)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cross = {
        "schema_version": 1,
        "inputs": [str(p) for p in report_paths],
        "rows": rows,
        "note": "Cross-GPU scaling built ONLY from per-step timings already present in the supplied "
                "report.json files; no second-hardware data is invented or estimated here.",
    }
    (output_dir / "cross_gpu_report.json").write_text(json.dumps(_native(cross), indent=2) + "\n")
    return cross


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Render campaign JSON as data-only Markdown")
    modes = ap.add_mutually_exclusive_group(required=True)
    modes.add_argument("--from-json", type=Path, metavar="REPORT_JSON")
    modes.add_argument("--compare-reports", nargs="+", metavar="REPORT_JSON")
    ap.add_argument("--output", type=Path, metavar="REPORT_MD")
    ap.add_argument("--output-dir", type=Path, help="Directory for cross_gpu_report.json")
    args = ap.parse_args(argv)
    if args.from_json:
        if args.output is None or args.output_dir is not None:
            ap.error("--from-json requires --output and does not accept --output-dir")
        if args.from_json.resolve() == args.output.resolve():
            ap.error("input JSON and output Markdown must be different files")
        write_report_md(json.loads(args.from_json.read_text()), args.output)
        return 0
    if args.output_dir is None or args.output is not None:
        ap.error("--compare-reports requires --output-dir and does not accept --output")
    cross = cross_gpu_report([Path(p) for p in args.compare_reports], args.output_dir)
    print(json.dumps(_native(cross), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
