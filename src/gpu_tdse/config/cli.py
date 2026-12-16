"""gpu-tdse-config: translate run.toml into CLI invocations.

Subcommands:
    validate <cfg>                schema + unit check, exit nonzero on error
    show <cfg>                    resolved values + unit conversions
    flags <cfg> <stage> [--m M]   one stage's flag line (ad-hoc reruns)
    plan <cfg> [...]              full bash pipeline to stdout
    resolve tau-p <propdir>       print t_arr.npy[-1] (pulse end, a.u.)
"""

from __future__ import annotations

import argparse
import shlex
import sys
from pathlib import Path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="gpu-tdse-config",
        description="Translate a run.toml into gpu-tdse CLI invocations.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_val = sub.add_parser("validate", help="Validate a run.toml")
    p_val.add_argument("config", type=Path)

    p_show = sub.add_parser("show", help="Print resolved config values")
    p_show.add_argument("config", type=Path)

    p_flags = sub.add_parser("flags", help="Print one stage's flags")
    p_flags.add_argument("config", type=Path)
    p_flags.add_argument("stage")
    p_flags.add_argument("--m", type=int, default=None)

    p_plan = sub.add_parser("plan", help="Print the full pipeline bash plan")
    p_plan.add_argument("config", type=Path)
    p_plan.add_argument("--skip-existing", action="store_true", default=False)
    p_plan.add_argument(
        "--only",
        action="append",
        default=None,
        metavar="STAGE",
        help="Restrict to these stages (repeatable).",
    )
    p_plan.add_argument(
        "--python",
        default=None,
        help="Python executable default baked into the plan "
        "(overridable at run time via $PYTHON).",
    )
    p_plan.add_argument(
        "--workdir",
        default=None,
        help="Override [run] workdir (resolved against the current directory).",
    )

    p_res = sub.add_parser("resolve", help="Resolve a runtime value from run outputs")
    p_res.add_argument("what", choices=["tau-p"])
    p_res.add_argument("propagation_dir", type=Path)

    args = parser.parse_args(argv)

    if args.command == "resolve":
        return _resolve(args)

    from gpu_tdse.config.schema import ConfigError, load_config

    try:
        cfg = load_config(args.config)
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.command == "validate":
        stages = ", ".join(cfg.enabled_stages()) or "(none)"
        print(f"OK: {cfg.path} — stages: {stages}")
        for line in cfg.conversions:
            print(f"  unit conversion: {line}")
        return 0

    if args.command == "show":
        return _show(cfg)

    if args.command == "flags":
        from gpu_tdse.config.emit import emit_stage_argv
        from gpu_tdse.config.schema import STAGE_MODULES

        if args.stage not in STAGE_MODULES:
            print(
                f"error: unknown stage {args.stage!r} "
                f"(choose from {', '.join(STAGE_MODULES)})",
                file=sys.stderr,
            )
            return 1
        try:
            argv_out = emit_stage_argv(cfg, args.stage, m=args.m)
        except ConfigError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        print(" ".join(shlex.quote(t) for t in argv_out))
        return 0

    if args.command == "plan":
        from gpu_tdse.config.plan import build_plan

        try:
            script = build_plan(
                cfg,
                skip_existing=args.skip_existing,
                only=args.only,
                python=args.python,
                workdir=args.workdir,
            )
        except (ConfigError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        sys.stdout.write(script)
        return 0

    raise AssertionError(f"unhandled command {args.command}")


def _resolve(args) -> int:
    t_arr = args.propagation_dir / "t_arr.npy"
    if not t_arr.is_file():
        print(f"error: {t_arr} not found (propagation incomplete?)", file=sys.stderr)
        return 2
    import numpy as np

    print(float(np.load(t_arr)[-1]))
    return 0


def _show(cfg) -> int:
    from gpu_tdse.config.emit import emit_stage_argv
    from gpu_tdse.config.schema import ConfigError

    print(f"config:  {cfg.path}")
    print(f"name:    {cfg.name}")
    print(f"workdir: {cfg.workdir}")
    if cfg.m_sectors is not None:
        print(f"sectors: m = {cfg.m_sectors} (combine weights {cfg.combine_weights})")
    for line in cfg.conversions:
        print(f"unit conversion: {line}")
    if cfg.env:
        for k, v in cfg.env.items():
            print(f"env: {k}={v}")
    for stage in cfg.enabled_stages():
        try:
            argv = emit_stage_argv(cfg, stage)
        except ConfigError as exc:
            print(f"\n[{stage}]  (flags incomplete without pipeline wiring: {exc})")
            continue
        print(f"\n[{stage}]")
        print("  " + " ".join(shlex.quote(t) for t in argv))
    return 0


if __name__ == "__main__":
    sys.exit(main())
