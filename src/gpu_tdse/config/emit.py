"""Turn a validated RunConfig into per-stage CLI argv lists."""

from __future__ import annotations

from pathlib import Path

from gpu_tdse.config.schema import (
    ConfigError,
    RunConfig,
    STAGE_META_KEYS,
    stage_schema,
)


class ShellExpr(str):
    """A value that is a shell expression (e.g. ``$(...)``), not a literal.

    The plan renderer wraps these in double quotes instead of shlex-quoting,
    so command substitution still happens at execution time.
    """


def _fmt(value: object) -> str:
    if isinstance(value, bool):
        raise ConfigError(f"boolean {value!r} reached scalar formatting (schema bug)")
    if isinstance(value, float):
        return repr(value)
    if isinstance(value, (int, str, Path)):
        return str(value)
    raise ConfigError(f"cannot format config value {value!r}")


def emit_stage_argv(
    cfg: RunConfig,
    stage: str,
    *,
    m: int | None = None,
    wiring: dict[str, object] | None = None,
) -> list[str]:
    """argv (flag tokens, no program name) for one pipeline stage.

    ``wiring`` carries the pipeline-managed dests (paths between stages,
    --out/--out-dir, lazy tau_p) supplied by the planner. ``m`` overrides the
    magnetic quantum number for per-sector runs.
    """
    schema = stage_schema(stage)

    candidates: dict[str, object] = dict(cfg.shared)
    stage_tbl = cfg.stages.get(stage, {})
    for k, v in stage_tbl.items():
        if k not in STAGE_META_KEYS:
            candidates[k] = v
    if m is not None and schema.has("m"):
        candidates["m"] = int(m)
    if wiring:
        candidates.update(wiring)

    positionals: list[str] = []
    argv: list[str] = []
    for dest, spec in schema.flags.items():
        if dest not in candidates:
            continue
        value = candidates[dest]
        if spec.option is None:
            positionals.append(_fmt(value))
            continue
        if spec.action == "store_true":
            if not isinstance(value, bool):
                raise ConfigError(f"[{stage}] {dest} must be true/false")
            if value:
                argv.append(spec.option)
            continue
        if spec.action == "store_false":
            if not isinstance(value, bool):
                raise ConfigError(f"[{stage}] {dest} must be true/false")
            # dest default True; config 'dest = false' asserts the flag
            # (e.g. apply_half_hanning = false -> --no-half-hanning).
            if not value:
                argv.append(spec.option)
            continue
        if spec.action == "append":
            if not isinstance(value, (list, tuple)):
                raise ConfigError(f"[{stage}] {dest} must be a list")
            for item in value:
                argv.extend([spec.option, item if isinstance(item, ShellExpr) else _fmt(item)])
            continue
        if isinstance(spec.nargs, int):
            if not isinstance(value, (list, tuple)) or len(value) != spec.nargs:
                raise ConfigError(
                    f"[{stage}] {dest} needs exactly {spec.nargs} values, got {value!r}"
                )
            argv.append(spec.option)
            argv.extend(_fmt(v) for v in value)
            continue
        # plain store
        argv.append(spec.option)
        argv.append(value if isinstance(value, ShellExpr) else _fmt(value))

    return positionals + argv
