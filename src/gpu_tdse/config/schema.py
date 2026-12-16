"""run.toml schema: introspected from the live CLI argparse parsers.

The single source of truth for flag names is the CLI itself: each stage
maps to one CLI module, and its parser is instantiated and inspected here,
so a flag rename in the CLI immediately invalidates stale config keys.
"""

from __future__ import annotations

import argparse
import difflib
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from gpu_tdse.config import units as U


class ConfigError(Exception):
    """A run.toml validation error with a human-actionable message."""


# ---------------------------------------------------------------------------
# Stage registry
# ---------------------------------------------------------------------------

# Pipeline order. Each stage name maps to (module, parser attribute).
STAGE_MODULES: dict[str, str] = {
    "calibrate": "gpu_tdse.cli.calibrate_potential",
    "ground": "gpu_tdse.cli.ground",
    "propagate": "gpu_tdse.cli.propagate",
    "tsurff": "gpu_tdse.cli.tsurff",
    "isurfv": "gpu_tdse.cli.isurfv",
    "isurfc": "gpu_tdse.cli.isurfc",
    "pmd": "gpu_tdse.cli.pmd",
    "combine": "gpu_tdse.cli.pmd_combine",
    "hhg": "gpu_tdse.cli.hhg",
}

# Sections whose keys fan out to every stage whose parser has the dest.
SHARED_SECTIONS = ("grid", "potential", "absorber", "numerics", "itp", "surface", "laser")

# Sections that are not stages and not shared physics.
META_SECTIONS = ("run", "env")

# Keys the pipeline wires itself (paths between stages). Setting them in
# run.toml is an error — they are derived from [run] workdir. ``tau_p`` is
# deliberately NOT here: it may be pinned in [isurfv] (else resolved lazily
# from t_arr.npy at execution time).
MANAGED_DESTS = frozenset(
    {
        "out",
        "out_dir",
        "ground_state",
        "buffer",
        "A_file",
        "alpha_file",
        "snapshot",
        "tsurff_amplitude",
        "amplitude",
        "isurfv_correction",
        "axes_file",
        "surface_buffer",
        "pmd",
        "weight",
        "run_dir",
        "run_config",
    }
)

# Config-only keys (consumed by the planner, never forwarded as flags).
RUN_KEYS = frozenset({"name", "workdir", "m_sectors"})
STAGE_META_KEYS = frozenset({"enabled"})
COMBINE_KEYS = frozenset({"weights"})


@dataclass(frozen=True)
class FlagSpec:
    dest: str
    option: str | None  # long option string; None for positionals
    action: str  # 'store', 'store_true', 'store_false', 'append'
    nargs: int | str | None
    required: bool


@dataclass
class StageSchema:
    name: str
    flags: dict[str, FlagSpec]  # dest -> spec

    def has(self, dest: str) -> bool:
        return dest in self.flags


def _load_parser(stage: str) -> argparse.ArgumentParser:
    import importlib

    mod = importlib.import_module(STAGE_MODULES[stage])
    return mod.build_parser()


def _introspect(stage: str) -> StageSchema:
    parser = _load_parser(stage)
    flags: dict[str, FlagSpec] = {}
    for action in parser._actions:  # noqa: SLF001 — argparse has no public API
        if isinstance(action, argparse._HelpAction):  # noqa: SLF001
            continue
        if action.option_strings:
            longs = [s for s in action.option_strings if s.startswith("--")]
            option = longs[0] if longs else action.option_strings[0]
        else:
            option = None
        if isinstance(action, argparse._StoreTrueAction):  # noqa: SLF001
            kind = "store_true"
        elif isinstance(action, argparse._StoreFalseAction):  # noqa: SLF001
            kind = "store_false"
        elif isinstance(action, argparse._AppendAction):  # noqa: SLF001
            kind = "append"
        else:
            kind = "store"
        flags[action.dest] = FlagSpec(
            dest=action.dest,
            option=option,
            action=kind,
            nargs=action.nargs,
            required=bool(action.required),
        )
    return StageSchema(name=stage, flags=flags)


_SCHEMA_CACHE: dict[str, StageSchema] = {}


def stage_schema(stage: str) -> StageSchema:
    if stage not in _SCHEMA_CACHE:
        _SCHEMA_CACHE[stage] = _introspect(stage)
    return _SCHEMA_CACHE[stage]


def all_known_dests() -> set[str]:
    dests: set[str] = set()
    for stage in STAGE_MODULES:
        dests |= set(stage_schema(stage).flags)
    return dests


# ---------------------------------------------------------------------------
# [laser] alias resolution (lab units -> CLI dests)
# ---------------------------------------------------------------------------


def _resolve_laser(section: dict, conversions: list[str]) -> dict:
    """Translate the [laser] table (plus its [laser.2] sub-table) into CLI dests."""
    out: dict[str, object] = {}
    tbl = dict(section)

    laser2_tbl = tbl.pop("2", None)

    def note(key, raw, dest, val):
        if isinstance(raw, str):
            conversions.append(f"[laser] {key} = {raw!r} -> --{dest.replace('_', '-')} {val:g}")

    # --- carrier: wavelength | frequency | photon_energy | omega -----------
    carrier = [k for k in ("wavelength", "frequency", "photon_energy", "omega", "omega_au") if k in tbl]
    if len(carrier) > 1:
        raise ConfigError(f"[laser] give exactly one of wavelength/frequency/photon_energy/omega (got {carrier})")
    if "wavelength" in tbl:
        q = U.parse_quantity(tbl.pop("wavelength"))
        if q.unit == "au":
            out["omega_au"] = q.value  # 'wavelength = "0.057 au"' means omega
        else:
            out["wavelength"] = U.wavelength_nm(q)
            note("wavelength", q.raw, "wavelength", out["wavelength"])
    elif "frequency" in tbl:
        q = U.parse_quantity(tbl.pop("frequency"))
        out["wavelength"] = U.frequency_to_wavelength_nm(q)
        note("frequency", q.raw, "wavelength", out["wavelength"])
    elif "photon_energy" in tbl:
        q = U.parse_quantity(tbl.pop("photon_energy"))
        out["omega_au"] = U.photon_energy_to_omega_au(q)
        note("photon_energy", q.raw, "omega_au", out["omega_au"])
    elif "omega" in tbl:
        out["omega_au"] = U.parse_quantity(tbl.pop("omega")).value  # a.u. by definition
    elif "omega_au" in tbl:
        out["omega_au"] = float(tbl.pop("omega_au"))

    # --- strength: intensity | field ---------------------------------------
    if "intensity" in tbl and "field" in tbl:
        raise ConfigError("[laser] give either intensity or field, not both")
    if "intensity" in tbl:
        q = U.parse_quantity(tbl.pop("intensity"))
        out["intensity"] = U.intensity_wcm2(q)
        note("intensity", q.raw, "intensity", out["intensity"])
    elif "field" in tbl:
        q = U.parse_quantity(tbl.pop("field"))
        out["E0_au"] = U.field_to_au(q)
        note("field", q.raw, "E0_au", out["E0_au"])

    # --- duration -----------------------------------------------------------
    if "duration" in tbl and "Ndur" in tbl:
        raise ConfigError("[laser] give either duration or Ndur, not both")
    if "duration" in tbl:
        q = U.parse_quantity(tbl.pop("duration"))
        if q.unit in ("fs", "as", "ps", "au") and q.unit is not None:
            out["gauss_fwhm_int_fs"] = U.time_to_fs(q)
            note("duration", q.raw, "gauss_fwhm_int_fs", out["gauss_fwhm_int_fs"])
        else:
            out["Ndur"] = U.cycles(q)
    if "Ndur" in tbl:
        out["Ndur"] = U.cycles(U.parse_quantity(tbl.pop("Ndur")))

    # --- cep in rad (allow "90 deg") ----------------------------------------
    if "cep" in tbl:
        out["cep"] = U.angle_rad(U.parse_quantity(tbl.pop("cep")))

    # --- second pulse --------------------------------------------------------
    if laser2_tbl is not None:
        _resolve_laser2(laser2_tbl, out, conversions)

    # Everything left passes through verbatim (envelope, chirp_xi, delay,
    # laser_start_tl, polarisation, ellipticity, helicity, auto_window, ...).
    for k, v in tbl.items():
        out[k] = v
    return out


def _resolve_laser2(tbl: dict, out: dict, conversions: list[str]) -> None:
    """[laser.2] -> the nargs=4 --laser2/--laser2-field-mvcm CLI flags.

    Tuple order is (LAMBDA_NM, AMPLITUDE, N_CYCLES, PHI); a silent reorder
    is a physics error.
    """
    tbl = dict(tbl)
    # wavelength / frequency
    if "wavelength" in tbl and "frequency" in tbl:
        raise ConfigError("[laser.2] give either wavelength or frequency, not both")
    if "wavelength" in tbl:
        lam = U.wavelength_nm(U.parse_quantity(tbl.pop("wavelength")))
    elif "frequency" in tbl:
        q = U.parse_quantity(tbl.pop("frequency"))
        lam = U.frequency_to_wavelength_nm(q)
        conversions.append(f"[laser.2] frequency = {q.raw!r} -> lambda {lam:g} nm")
    else:
        raise ConfigError("[laser.2] needs wavelength or frequency")

    if "n_cycles" not in tbl:
        raise ConfigError("[laser.2] needs n_cycles")
    ncyc = U.cycles(U.parse_quantity(tbl.pop("n_cycles")))
    phi = U.angle_rad(U.parse_quantity(tbl.pop("cep"))) if "cep" in tbl else 0.0

    if "intensity" in tbl and "field" in tbl:
        raise ConfigError("[laser.2] give either intensity or field, not both")
    if "field" in tbl:
        q = U.parse_quantity(tbl.pop("field"))
        e_mvcm = U.field_to_mvcm(q)
        conversions.append(f"[laser.2] field = {q.raw!r} -> {e_mvcm:g} MV/cm")
        out["laser2_field_mvcm"] = [lam, e_mvcm, ncyc, phi]
    elif "intensity" in tbl:
        q = U.parse_quantity(tbl.pop("intensity"))
        out["laser2"] = [lam, U.intensity_wcm2(q), ncyc, phi]
    else:
        raise ConfigError("[laser.2] needs intensity or field")

    for key, dest in (
        ("ellipticity", "laser2_ellipticity"),
        ("envelope", "laser2_envelope"),
        ("helicity", "laser2_helicity"),
        ("ramp_cycles", "laser2_ramp_cycles"),
    ):
        if key in tbl:
            out[dest] = tbl.pop(key)
    if "angle" in tbl:
        out["laser2_angle"] = U.angle_deg(U.parse_quantity(tbl.pop("angle")))
    if tbl:
        raise ConfigError(f"[laser.2] unknown keys: {sorted(tbl)}")


# ---------------------------------------------------------------------------
# Config loading + validation
# ---------------------------------------------------------------------------


@dataclass
class RunConfig:
    path: Path
    name: str
    workdir: Path  # resolved relative to the config file's directory
    m_sectors: list[int] | None
    shared: dict[str, object]  # merged shared-section dests
    stages: dict[str, dict[str, object]]  # stage -> stage-table dests (overrides)
    combine_weights: list[float] | None
    env: dict[str, object]
    conversions: list[str] = field(default_factory=list)

    def stage_enabled(self, stage: str) -> bool:
        if stage not in self.stages:
            return False
        return bool(self.stages[stage].get("enabled", True))

    def enabled_stages(self) -> list[str]:
        return [s for s in STAGE_MODULES if self.stage_enabled(s)]

    def is_elliptical(self) -> bool:
        """True when the run propagates the elliptical (xy-plane) path."""
        for tbl in (self.stages.get("propagate", {}), self.shared):
            if "polarisation" in tbl:
                return str(tbl["polarisation"]) == "elliptical"
        return False


def _validate_isurfv_tsurff_pairing(cfg: RunConfig) -> None:
    """Refuse an i-SURFV deck whose t-SURFF half cannot be the right one.

    i-SURFV supplies the exact field-free tail of the surface-flux integral
    (Tulsky-Bauer 2020 Eq. 11/17/19), so the t-SURFF half it's added to must
    be the untapered ``[0, tau_p]`` integral, not a half-Hanning-tapered
    or past-``tau_p`` one (the planner enforces this by wiring a dedicated
    ``tsurff-taup`` pass when needed).

    The remaining hazard this catches statically is ``t_final < tau_p``
    when both are literals; everything else (snapshot correctness) is
    checked at runtime via ``require_snapshot_at_tau_p``, which is sound
    where a static guess is not.
    """
    if not cfg.stage_enabled("isurfv"):
        return
    t_final = cfg.stages.get("propagate", {}).get("t_final")
    tau_p = cfg.stages.get("isurfv", {}).get("tau_p")
    if not (isinstance(t_final, (int, float)) and isinstance(tau_p, (int, float))):
        return
    if float(t_final) < float(tau_p) - 1e-9:
        raise ConfigError(
            f"{cfg.path}: [propagate] t_final = {float(t_final)} stops before "
            f"[isurfv] tau_p = {float(tau_p)}; the run never reaches the pulse "
            "end the resolvent is seeded at."
        )


def _validate_shared_keys_reach_a_stage(cfg: RunConfig) -> None:
    """Refuse a shared key that no *enabled* stage would consume.

    Shared-section keys are checked against the union of all stage schemas,
    so a key whose only home is a disabled stage validates clean and is
    then silently dropped by ``emit_stage_argv`` (e.g. ``[grid] k_max`` in
    a propagate-only deck). Name the stages that would take it so the fix
    is either enabling one or moving the key.
    """
    enabled = cfg.enabled_stages()
    reachable: set[str] = set()
    for stage in enabled:
        reachable |= set(stage_schema(stage).flags)

    for key in cfg.shared:
        if key in reachable:
            continue
        takers = [s for s in STAGE_MODULES if stage_schema(s).has(key)]
        raise ConfigError(
            f"{cfg.path}: '{key}' is set but no enabled stage takes it "
            f"(enabled: {', '.join(enabled) or 'none'}). It belongs to "
            f"{', '.join(takers)} — enable one of those, or delete the key. "
            "Left as-is it would be silently dropped from every command line."
        )


def _suggest(key: str, candidates: set[str]) -> str:
    close = difflib.get_close_matches(key, sorted(candidates), n=1)
    return f"; did you mean {close[0]!r}?" if close else ""


def load_config(path: str | Path) -> RunConfig:
    path = Path(path).resolve()
    try:
        raw = tomllib.loads(path.read_text())
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"{path}: TOML parse error: {exc}") from None

    known_sections = set(SHARED_SECTIONS) | set(META_SECTIONS) | set(STAGE_MODULES)
    for section in raw:
        if section not in known_sections:
            raise ConfigError(
                f"{path}: unknown section [{section}]{_suggest(section, known_sections)}"
            )

    run_tbl = dict(raw.get("run", {}))
    for k in run_tbl:
        if k not in RUN_KEYS:
            raise ConfigError(f"{path}: unknown key '{k}' in [run]{_suggest(k, set(RUN_KEYS))}")
    name = str(run_tbl.get("name", path.stem))
    workdir = Path(run_tbl.get("workdir", "work"))
    if not workdir.is_absolute():
        workdir = (path.parent / workdir).resolve()
    m_sectors = run_tbl.get("m_sectors")
    if m_sectors is not None:
        m_sectors = [int(m) for m in m_sectors]

    conversions: list[str] = []

    # Shared sections -> one merged dest dict. Collisions across sections are
    # config bugs (each dest belongs to exactly one section by convention).
    shared: dict[str, object] = {}
    for section in SHARED_SECTIONS:
        tbl = raw.get(section)
        if tbl is None:
            continue
        resolved = _resolve_laser(tbl, conversions) if section == "laser" else dict(tbl)
        for k, v in resolved.items():
            if k in shared:
                raise ConfigError(f"{path}: key '{k}' set in two shared sections")
            shared[k] = v

    # Stage tables.
    stages: dict[str, dict[str, object]] = {}
    combine_weights = None
    for stage in STAGE_MODULES:
        tbl = raw.get(stage)
        if tbl is None:
            continue
        tbl = dict(tbl)
        if stage == "combine" and "weights" in tbl:
            combine_weights = [float(w) for w in tbl.pop("weights")]
        stages[stage] = tbl

    env = dict(raw.get("env", {}))

    cfg = RunConfig(
        path=path,
        name=name,
        workdir=workdir,
        m_sectors=m_sectors,
        shared=shared,
        stages=stages,
        combine_weights=combine_weights,
        env=env,
        conversions=conversions,
    )
    _validate(cfg)
    return cfg


def _validate(cfg: RunConfig) -> None:
    known = all_known_dests()

    for key in cfg.shared:
        if key in MANAGED_DESTS:
            raise ConfigError(
                f"{cfg.path}: '{key}' is wired by the pipeline (derived from "
                f"[run] workdir) — remove it from the config"
            )
        if key not in known:
            raise ConfigError(
                f"{cfg.path}: unknown key '{key}' (no CLI stage takes it)"
                f"{_suggest(key, known)}"
            )

    for stage, tbl in cfg.stages.items():
        schema = stage_schema(stage)
        for key in tbl:
            if key in STAGE_META_KEYS:
                continue
            if key in MANAGED_DESTS:
                raise ConfigError(
                    f"{cfg.path}: [{stage}] '{key}' is wired by the pipeline — "
                    f"remove it from the config"
                )
            if not schema.has(key):
                raise ConfigError(
                    f"{cfg.path}: [{stage}] unknown key '{key}' for "
                    f"gpu-tdse-{stage}{_suggest(key, set(schema.flags))}"
                )

    _validate_shared_keys_reach_a_stage(cfg)

    if cfg.m_sectors is not None and cfg.combine_weights is not None:
        if len(cfg.m_sectors) != len(cfg.combine_weights):
            raise ConfigError(
                f"{cfg.path}: [combine] weights ({len(cfg.combine_weights)}) must "
                f"pair with [run] m_sectors ({len(cfg.m_sectors)})"
            )
    if cfg.stage_enabled("combine"):
        if cfg.m_sectors is None:
            raise ConfigError(f"{cfg.path}: [combine] requires [run] m_sectors")
        if cfg.combine_weights is None:
            raise ConfigError(f"{cfg.path}: [combine] needs weights = [...]")

    _validate_isurfv_tsurff_pairing(cfg)

    for key, val in cfg.env.items():
        if not isinstance(val, (str, int, float)):
            raise ConfigError(f"{cfg.path}: [env] {key} must be a string or number")
