"""Assemble the full pipeline bash plan from a RunConfig.

The plan is a plain, inspectable bash script printed to stdout:
stage sequencing, per-m sector loops (unrolled), directory layout,
inter-stage file wiring, optional skip-existing guards, and the lazy
``tau_p`` resolution for i-SURFV. ``scripts/run.sh`` validates, renders the
plan to a temp file, and executes it.
"""

from __future__ import annotations

import shlex
from pathlib import Path

from gpu_tdse.config.emit import ShellExpr, emit_stage_argv
from gpu_tdse.config.schema import ConfigError, RunConfig, STAGE_MODULES

# Stage -> module for `python -m` invocation.
_MODULES = {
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
assert set(_MODULES) == set(STAGE_MODULES)

# Completion sentinel per stage (relative to that stage's output dir), used
# by --skip-existing.
_SENTINELS = {
    "ground": "psi_initial.npz",
    "propagate": "run_config.json",
    "tsurff": "tsurff_amplitude.npy",
    "isurfv": "isurfv_amplitude_correction.npy",
    # Written by both the linear and elliptical i-SURFC paths.
    "isurfc": "isurfc_meta.json",
    "pmd": "pmd.npy",
    "combine": "pmd.npy",
}


def _q(token: str) -> str:
    if isinstance(token, ShellExpr):
        return f'"{token}"'
    return shlex.quote(token)


def _render_cmd(label: str, program: list[str], argv: list[str]) -> str:
    """One run_step invocation, wrapped one-flag-per-line for readability."""
    lines = [f"run_step {shlex.quote(label)} {' '.join(program)} \\"]
    # group argv into flag+values chunks
    chunks: list[list[str]] = []
    for tok in argv:
        if tok.startswith("--") or not chunks:
            chunks.append([tok])
        else:
            chunks[-1].append(tok)
    for i, chunk in enumerate(chunks):
        tail = " \\" if i < len(chunks) - 1 else ""
        lines.append("  " + " ".join(_q(t) for t in chunk) + tail)
    return "\n".join(lines)


class _Layout:
    """Directory layout under [run] workdir for one sector (or flat run)."""

    def __init__(self, workdir: Path, m: int | None):
        base = workdir if m is None else workdir / f"m{m}"
        self.base = base
        self.ground = base / "ground"
        self.propagation = base / "propagation"
        self.tsurff = base / "postpass" / "tsurff"
        self.tsurff_taup = base / "postpass" / "tsurff_taup"
        self.isurfv = base / "postpass" / "isurfv"
        self.isurfc = base / "postpass" / "isurfc"
        self.pmd = base / "postpass" / "pmd"
        self.pmd_isurfv = base / "postpass" / "pmd_isurfv"


def _isurfv_taup_amplitude(cfg: RunConfig) -> bool:
    """True when the plan emits a tsurff-taup pass, i.e. an amplitude that can
    replace postpass/tsurff for the i-SURFV leg. Mirrors the emit condition."""
    if not cfg.stage_enabled("isurfv"):
        return False
    if _is_elliptical(cfg):
        return True
    # Linear: only when [tsurff] is not already the untapered [0, tau_p]
    # pass i-SURFV needs.
    return not _linear_tsurff_is_rectangular_taup(cfg)


def _linear_tsurff_is_rectangular_taup(cfg: RunConfig) -> bool:
    """True when a linear deck's [tsurff] is itself the i-SURFV-shaped pass.

    i-SURFV supplies the field-free tail of the surface-flux integral
    (Tulsky-Bauer 2020 Eq. 11/17/19), so the t-SURFF half must be the
    untapered [0, tau_p] integral (no half-Hanning taper, no flux past
    tau_p) for the two to combine without double-counting.
    """
    tsurff = cfg.stages.get("tsurff", {})
    if not cfg.stage_enabled("tsurff"):
        return False
    if tsurff.get("apply_half_hanning") is not False:
        return False
    if "t_max" not in tsurff and "cycles_max" not in tsurff:
        return False
    t_max = tsurff.get("t_max")
    tau_p = cfg.stages.get("isurfv", {}).get("tau_p")
    if isinstance(t_max, (int, float)) and isinstance(tau_p, (int, float)):
        return abs(float(t_max) - float(tau_p)) <= 1e-6
    return True


def _propagate_snapshot_at(cfg: RunConfig) -> tuple[float | None, str | None]:
    """``(--snapshot-at value, plan note)`` for the main propagate stage.

    An extended-window deck (``t_final > tau_p``) needs psi(tau_p) for the
    i-SURFV resolvent, but ``phi_taup_snapshot.npy`` is written at
    end-of-run. ``--snapshot-at`` is set to ``tau_p`` snapped to the ``dt``
    grid (``round(tau_p/dt)*dt``, within ``require_snapshot_at_tau_p``'s
    ``2*dt`` slack); the note is emitted when the snap moves the value.

    An explicit ``[propagate] snapshot_at`` passes through unsnapped, but
    must agree with a pinned ``[isurfv] tau_p`` or validation fails here
    rather than silently seeding the resolvent with the wrong state.
    """
    prop = cfg.stages.get("propagate", {})
    # snapshot_at may also arrive through a shared section (it fans out by dest),
    # where emit_stage_argv would pick it up and the wiring would then silently
    # overwrite it.
    explicit = prop.get("snapshot_at", cfg.shared.get("snapshot_at"))
    tau_val = cfg.stages.get("isurfv", {}).get("tau_p")
    both_on = cfg.stage_enabled("isurfv") and cfg.stage_enabled("propagate")
    t_final_val = prop.get("t_final")
    snapped = None
    note = None
    if both_on and isinstance(tau_val, (int, float)):
        dt = prop.get("dt", cfg.shared.get("dt"))
        if not isinstance(dt, (int, float)) or float(dt) <= 0.0:
            raise ConfigError(
                f"{cfg.path}: [propagate] needs a positive dt to snap "
                f"--snapshot-at to the step grid (tau_p = {float(tau_val)})."
            )
        # cli.propagate propagates from t0 = 0 on both polarisations.
        n_snap = round(float(tau_val) / float(dt))
        snapped = n_snap * float(dt)
        if abs(snapped - float(tau_val)) > 1e-9 * max(1.0, abs(snapped)):
            note = (
                f"snapshot: --snapshot-at snapped to the dt grid, "
                f"[isurfv] tau_p = {float(tau_val)!r} -> {snapped!r} "
                f"(step {n_snap} of dt = {float(dt)!r})"
            )
    if explicit is not None:
        # Validate whenever tau_p is pinned, not only when the flag is
        # needed: a wrong explicit snapshot_at is the same deck bug either
        # way, it just fails one propagation later.
        if snapped is not None and abs(float(explicit) - snapped) > 1e-9:
            raise ConfigError(
                f"{cfg.path}: [propagate] snapshot_at = {float(explicit)} but "
                f"[isurfv] tau_p = {float(tau_val)} (on the dt grid: {snapped}); "
                "i-SURFV reads phi_taup_snapshot.npy and needs psi(tau_p). Drop "
                "snapshot_at (the planner sets it) or make the two agree."
            )
        return float(explicit), None
    needed = (
        snapped is not None
        and isinstance(t_final_val, (int, float))
        and float(t_final_val) > float(tau_val) + 1e-9
    )
    return (snapped, note) if needed else (None, None)


def _is_elliptical(cfg: RunConfig) -> bool:
    """True when the run propagates the elliptical (xy-plane) path.

    Lives on RunConfig so schema-level validation can reach it too (schema
    cannot import plan).
    """
    return cfg.is_elliptical()


def _calibration_json(cfg: RunConfig) -> Path:
    user = cfg.shared.get("potential_json")
    if user is not None:
        p = Path(str(user))
        return p if p.is_absolute() else (cfg.path.parent / p).resolve()
    atom = cfg.shared.get("atom", cfg.stages.get("calibrate", {}).get("atom", "Ar"))
    state = cfg.shared.get(
        "initial_state", cfg.stages.get("calibrate", {}).get("initial_state", "3p")
    )
    fit = cfg.stages.get("calibrate", {}).get("fit_param", "a3")
    return cfg.workdir / "calibration" / f"{atom}_{state}_{fit}_calibration.json".lower()


def build_plan(
    cfg: RunConfig,
    *,
    skip_existing: bool = False,
    only: list[str] | None = None,
    python: str | None = None,
    workdir: str | Path | None = None,
) -> str:
    if workdir is not None:
        cfg.workdir = Path(workdir).resolve()
    stages = cfg.enabled_stages()
    if only:
        unknown = set(only) - set(STAGE_MODULES)
        if unknown:
            raise ValueError(f"--only: unknown stages {sorted(unknown)}")
        stages = [s for s in stages if s in only]

    # [pmd] needs an amplitude from [tsurff] or an i-SURFV tsurff-taup pass;
    # if neither is enabled, catch it now rather than after paying for the
    # propagation. Keyed off stage_enabled (the deck), not `stages` (--only
    # filtering), so `--only pmd` isn't mistaken for a disabled stage.
    if (
        not cfg.stage_enabled("tsurff")
        and not _isurfv_taup_amplitude(cfg)
        and cfg.stage_enabled("pmd")
    ):
        raise ConfigError(
            "[tsurff] is disabled but [pmd] reads "
            "postpass/tsurff/tsurff_amplitude.npy, and this deck has no "
            "i-SURFV leg to emit the tsurff-taup pass that could stand in for "
            "it. Enable [tsurff], or disable [pmd] too."
        )

    sectors: list[int | None] = (
        list(cfg.m_sectors) if cfg.m_sectors is not None else [None]
    )

    # Keyed off the DECK, not `stages`: `--only propagate` must still produce
    # the snapshot a later `--only isurfv` will read.
    snapshot_at, snapshot_note = _propagate_snapshot_at(cfg)

    cal_json = _calibration_json(cfg) if cfg.stage_enabled("calibrate") else None
    # When a calibration stage runs, its JSON feeds every stage that takes
    # --potential-json (unless the user pinned potential_json themselves,
    # in which case calibrate writes to that same path).
    potential_wiring: dict[str, object] = {}
    if cal_json is not None:
        potential_wiring["potential_json"] = str(cal_json)
    elif "potential_json" in cfg.shared:
        p = Path(str(cfg.shared["potential_json"]))
        potential_wiring["potential_json"] = str(
            p if p.is_absolute() else (cfg.path.parent / p).resolve()
        )

    python_line = f'PYTHON="${{PYTHON:-{python or "python"}}}"'

    out: list[str] = []
    w = out.append
    w("#!/usr/bin/env bash")
    w(f"# Generated by gpu-tdse-config from {cfg.path}")
    w(f"# Run name: {cfg.name}")
    for line in cfg.conversions:
        w(f"# unit conversion: {line}")
    if snapshot_note:
        w(f"# {snapshot_note}")
    w("set -Eeuo pipefail")
    w("")
    for key, val in cfg.env.items():
        w(f"export {key}={shlex.quote(str(val))}")
    w(python_line)
    w('export PYTHONUNBUFFERED=1')
    # Every run_config.json written under this plan records the deck path
    # it came from, for provenance (io.write_run_config stamps it).
    w(f"export GPU_TDSE_DECK={shlex.quote(str(cfg.path))}")
    w("")
    w("run_step() {")
    w('  local label="$1"; shift')
    w('  echo ""')
    w('  echo "=== ${label} ==="')
    w('  local t0=${SECONDS}')
    w('  "$@"')
    w('  echo "=== ${label} done in $((SECONDS - t0))s ==="')
    w("}")
    w("")
    w("require_file() {")
    w('  [[ -f "$1" ]] || { echo "missing required file: $1" >&2; exit 2; }')
    w("}")
    w("")
    w(f"mkdir -p {shlex.quote(str(cfg.workdir))}")
    w(f"cp {shlex.quote(str(cfg.path))} {shlex.quote(str(cfg.workdir / 'config_used.toml'))}")
    w("")

    def emit_stage(
        stage: str,
        label: str,
        out_dir: Path | None,
        wiring: dict[str, object],
        m: int | None,
        guard_files: list[str] | None = None,
        sentinel_path: Path | None = None,
    ) -> None:
        argv = emit_stage_argv(cfg, stage, m=m, wiring={**potential_wiring, **wiring})
        cmd = _render_cmd(label, ['"${PYTHON}"', "-m", _MODULES[stage]], argv)
        if out_dir is not None:
            w(f"mkdir -p {shlex.quote(str(out_dir))}")
        for gf in guard_files or []:
            w(f"require_file {shlex.quote(gf)}")
        if skip_existing and sentinel_path is not None:
            spath = shlex.quote(str(sentinel_path))
            w(f"if [[ -f {spath} ]]; then")
            w(f'  echo "skip {label}: sentinel exists ({spath})"')
            w("else")
            for line in cmd.splitlines():
                w("  " + line)
            w("fi")
            w("")
        else:
            w(cmd)
            w("")

    # --- calibrate (once, before sectors) -----------------------------------
    if "calibrate" in stages:
        assert cal_json is not None
        w(f"mkdir -p {shlex.quote(str(cal_json.parent))}")
        argv = emit_stage_argv(cfg, "calibrate", wiring={"out": str(cal_json)})
        cmd = _render_cmd("calibrate", ['"${PYTHON}"', "-m", _MODULES["calibrate"]], argv)
        if skip_existing:
            spath = shlex.quote(str(cal_json))
            w(f"if [[ -f {spath} ]]; then")
            w(
                f'  echo "skip calibrate: {spath} exists — WARNING: stale if '
                f'[grid]/[itp]/[numerics] changed since it was written"'
            )
            w("else")
            for line in cmd.splitlines():
                w("  " + line)
            w("fi")
            w("")
        else:
            w(cmd)
            w("")

    # --- per-sector pipeline -------------------------------------------------
    for m in sectors:
        lay = _Layout(cfg.workdir, m)
        tag = "" if m is None else f"_m{m}"

        if "ground" in stages:
            emit_stage(
                "ground",
                f"ground{tag}",
                lay.ground,
                {"out": str(lay.ground)},
                m,
                sentinel_path=lay.ground / _SENTINELS["ground"],
            )
        if "propagate" in stages:
            prop_wiring: dict[str, object] = {
                "ground_state": str(lay.ground / "psi_initial.npz"),
                "out": str(lay.propagation),
            }
            if snapshot_at is not None:
                prop_wiring["snapshot_at"] = snapshot_at
            emit_stage(
                "propagate",
                f"propagate{tag}",
                lay.propagation,
                prop_wiring,
                m,
                guard_files=[str(lay.ground / "psi_initial.npz")] if "ground" in stages else None,
                sentinel_path=lay.propagation / _SENTINELS["propagate"],
            )
        if "tsurff" in stages:
            emit_stage(
                "tsurff",
                f"tsurff{tag}",
                lay.tsurff,
                {
                    "buffer": str(lay.propagation / "surface_buffer.h5"),
                    "A_file": str(lay.propagation / "A_t.npy"),
                    "out_dir": str(lay.tsurff),
                },
                m,
                guard_files=[str(lay.propagation / "surface_buffer.h5")],
                sentinel_path=lay.tsurff / _SENTINELS["tsurff"],
            )
        if "isurfv" in stages:
            elliptical = _is_elliptical(cfg)
            # Dedicated untapered [0, tau_p] surface pass for i-SURFV;
            # always on the elliptical path, on the linear path only when
            # [tsurff] isn't already that pass (see
            # _linear_tsurff_is_rectangular_taup).
            needs_taup = _isurfv_taup_amplitude(cfg)
            tau_pinned = "tau_p" in cfg.stages.get("isurfv", {})
            tau_expr = ShellExpr(
                f'$("${{PYTHON}}" -m gpu_tdse.config.cli resolve tau-p {shlex.quote(str(lay.propagation))})'
            )
            amp_dir = lay.tsurff
            # phi_taup_snapshot.npy in propagation/ is psi(tau_p): an
            # extended window passes --snapshot-at tau_p above to guarantee
            # this.
            snap_dir = lay.propagation
            if needs_taup:
                # i-SURFV needs the untapered [0, tau_p] surface integral
                # as its amplitude; the full-window half-Hanning [tsurff]
                # amplitude is the t-SURFF observable, not a valid input.
                # Emit a second, truncated, untapered tsurff pass and wire
                # i-SURFV (and its PMD) to it.
                amp_dir = lay.tsurff_taup
                taup_wiring: dict[str, object] = {
                    "buffer": str(lay.propagation / "surface_buffer.h5"),
                    "A_file": str(lay.propagation / "A_t.npy"),
                    "out_dir": str(lay.tsurff_taup),
                    "apply_half_hanning": False,
                    "t_max": (
                        cfg.stages["isurfv"]["tau_p"] if tau_pinned else tau_expr
                    ),
                }
                taup_guards = [str(lay.propagation / "surface_buffer.h5")]
                if not tau_pinned:
                    taup_guards.append(str(lay.propagation / "t_arr.npy"))
                emit_stage(
                    "tsurff",
                    f"tsurff-taup{tag}",
                    lay.tsurff_taup,
                    taup_wiring,
                    m,
                    guard_files=taup_guards,
                    sentinel_path=lay.tsurff_taup / _SENTINELS["tsurff"],
                )
            wiring: dict[str, object] = {
                "snapshot": str(snap_dir / "phi_taup_snapshot.npy"),
                "tsurff_amplitude": str(amp_dir / "tsurff_amplitude.npy"),
                "out_dir": str(lay.isurfv),
            }
            if elliptical:
                # cli.isurfv's default alpha(tau_p) lookup sits next to the
                # amplitude file (a postpass dir); wire the propagation
                # buffer explicitly instead (alpha(tau_p) is identical there).
                wiring["surface_buffer"] = str(
                    lay.propagation / "surface_buffer.h5"
                )
            guards = [str(snap_dir / "phi_taup_snapshot.npy")]
            if not tau_pinned:
                t_arr = lay.propagation / "t_arr.npy"
                guards.append(str(t_arr))
                wiring["tau_p"] = tau_expr
            emit_stage(
                "isurfv",
                f"isurfv{tag}",
                lay.isurfv,
                wiring,
                m,
                guard_files=guards,
                sentinel_path=lay.isurfv / _SENTINELS["isurfv"],
            )
        if "isurfc" in stages:
            # i-SURFC takes no t-SURFF amplitude (its premise is a(t_x) = 0);
            # it needs the k grid from pmd_axes.npz and the propagation dir
            # for the run_config.json / norm_energy.npy precondition checks.
            wiring = {
                "snapshot": str(lay.propagation / "phi_taup_snapshot.npy"),
                "run_dir": str(lay.propagation),
                "out_dir": str(lay.isurfc),
                # Ground state for the absorption-gate denominator
                # 1 - |<psi0|phi(tau_p)>|^2; propagate is handed it from
                # ground/ and doesn't copy it into propagation/.
                "ground_state": str(lay.ground / "psi_initial.npz"),
            }
            guards = [str(lay.propagation / "phi_taup_snapshot.npy")]
            if "tsurff" in stages:
                # Share the t-SURFF grid so the spectra are directly
                # comparable. Standalone, i-SURFC builds its own grid and
                # needs no t-SURFF stage.
                wiring["axes_file"] = str(lay.tsurff / "pmd_axes.npz")
                guards.append(str(lay.tsurff / "pmd_axes.npz"))
            if "tau_p" not in cfg.stages.get("isurfc", {}):
                t_arr = lay.propagation / "t_arr.npy"
                guards.append(str(t_arr))
                wiring["tau_p"] = ShellExpr(
                    f'$("${{PYTHON}}" -m gpu_tdse.config.cli resolve tau-p {shlex.quote(str(lay.propagation))})'
                )
            emit_stage(
                "isurfc",
                f"isurfc{tag}",
                lay.isurfc,
                wiring,
                m,
                guard_files=guards,
                sentinel_path=lay.isurfc / _SENTINELS["isurfc"],
            )
        if "pmd" in stages:
            if _isurfv_taup_amplitude(cfg):
                # Method-consistent pair: t-SURFF PMD (full-window tapered
                # amplitude, no correction) and i-SURFV PMD (untapered
                # tau_p amplitude + resolvent correction). Merging the
                # correction into the full-window amplitude would
                # double-count post-pulse flux, hence the split on both
                # polarisations.
                #
                # The t-SURFF half only exists if [tsurff] is enabled —
                # disabling it on a stop-at-pulse deck (where both surface
                # passes cover the same window) skips a redundant pass. Do
                # not point this PMD at tsurff_taup instead: that amplitude
                # is untapered and truncated, not the t-SURFF observable.
                if cfg.stage_enabled("tsurff"):
                    emit_stage(
                        "pmd",
                        f"pmd{tag}",
                        lay.pmd,
                        {
                            "amplitude": str(lay.tsurff / "tsurff_amplitude.npy"),
                            "out_dir": str(lay.pmd),
                        },
                        m,
                        sentinel_path=lay.pmd / _SENTINELS["pmd"],
                    )
                emit_stage(
                    "pmd",
                    f"pmd-isurfv{tag}",
                    lay.pmd_isurfv,
                    {
                        "amplitude": str(lay.tsurff_taup / "tsurff_amplitude.npy"),
                        "isurfv_correction": str(
                            lay.isurfv / "isurfv_amplitude_correction.npy"
                        ),
                        "out_dir": str(lay.pmd_isurfv),
                    },
                    m,
                    sentinel_path=lay.pmd_isurfv / _SENTINELS["pmd"],
                )
            else:
                # No taup pass: [tsurff] is itself the untapered [0, tau_p]
                # integral, so the correction merges into that single
                # amplitude.
                wiring = {
                    "amplitude": str(lay.tsurff / "tsurff_amplitude.npy"),
                    "out_dir": str(lay.pmd),
                }
                if cfg.stage_enabled("isurfv"):
                    wiring["isurfv_correction"] = str(
                        lay.isurfv / "isurfv_amplitude_correction.npy"
                    )
                emit_stage(
                    "pmd",
                    f"pmd{tag}",
                    lay.pmd,
                    wiring,
                    m,
                    sentinel_path=lay.pmd / _SENTINELS["pmd"],
                )
        if "hhg" in stages:
            emit_stage(
                "hhg",
                f"hhg{tag}",
                None,
                {"run_dir": str(lay.propagation)},
                m,
            )

    # --- combine (after sectors) ----------------------------------------------
    if "combine" in stages and cfg.m_sectors is not None:

        def emit_combine(label: str, leg: str) -> None:
            combined = cfg.workdir / "combined" / leg
            pmd_paths = [
                str(getattr(_Layout(cfg.workdir, m), leg) / "pmd.npy")
                for m in cfg.m_sectors
            ]
            emit_stage(
                "combine",
                label,
                combined,
                {
                    "pmd": pmd_paths,
                    "weight": list(cfg.combine_weights or []),
                    "out_dir": str(combined),
                },
                None,
                guard_files=pmd_paths,
                sentinel_path=combined / _SENTINELS["combine"],
            )

        # Combine each PMD leg the per-sector block actually emitted,
        # mirroring the [pmd] conditions: when the tau_p split fires there
        # are two legs (postpass/pmd = t-SURFF, postpass/pmd_isurfv =
        # corrected); with [tsurff] disabled only the i-SURFV leg exists.
        taup = _isurfv_taup_amplitude(cfg)
        if not taup or cfg.stage_enabled("tsurff"):
            emit_combine("pmd-combine", "pmd")
        if taup:
            emit_combine("pmd-combine-isurfv", "pmd_isurfv")

    w(f'echo ""')
    w(f'echo "pipeline complete: {cfg.workdir}"')
    return "\n".join(out) + "\n"
