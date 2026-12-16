#!/usr/bin/env python3
"""Run the fixed five-case, 13-run HASTA validation campaign.

Qprop references are bundled; Qprop is not executed. HHG has only a parity
role. The other cases add t-SURFF+i-SURFV production and Coulomb i-SURFC
reference runs. --list-queue and --compare-only never launch propagation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import signal
import subprocess
import sys
import time
import tomllib
from datetime import datetime, timezone
from pathlib import Path

VALIDATION_DIR = Path(__file__).resolve().parent
RELEASE_DIR = VALIDATION_DIR.parent

MANIFEST_SCHEMA_VERSION = 1
CASES = ("longwave", "hhg", "attoclock", "vortex", "lissajous")
ROLES = ("parity", "production", "reference")
RUN_META_NAME = "campaign_run_meta.json"


# --------------------------------------------------------------------------
# Manifest (validation/campaign.toml)
# --------------------------------------------------------------------------

def load_manifest(path: Path) -> dict:
    if not path.exists():
        raise SystemExit(f"--manifest not found: {path}")
    with path.open("rb") as f:
        manifest = tomllib.load(f)
    version = manifest.get("schema_version")
    if version != MANIFEST_SCHEMA_VERSION:
        raise SystemExit(
            f"{path}: unsupported campaign.toml schema_version {version!r} "
            f"(expected {MANIFEST_SCHEMA_VERSION})"
        )
    cases = manifest.get("cases")
    if not isinstance(cases, dict) or set(cases) != set(CASES):
        raise SystemExit(
            f"{path}: [cases] must define exactly {sorted(CASES)}, got {sorted(cases or {})}"
        )
    for case, cfg in cases.items():
        observable = cfg.get("observable")
        if observable not in ("pmd", "hhg"):
            raise SystemExit(
                f"{path}: case {case!r} observable must be 'pmd' or 'hhg', got {observable!r}"
            )
        if observable == "pmd":
            low_k_max = cfg.get("low_k_max")
            if not isinstance(low_k_max, (int, float)) or isinstance(low_k_max, bool) or not (low_k_max > 0):
                raise SystemExit(f"{path}: case {case!r} (observable=pmd) missing positive low_k_max")
        elif "low_k_max" in cfg:
            raise SystemExit(f"{path}: case {case!r} (observable=hhg) must not set low_k_max")
        if not isinstance(cfg.get("reference_status"), str):
            raise SystemExit(f"{path}: case {case!r} missing string reference_status")
        if not isinstance(cfg.get("design_notes"), list):
            raise SystemExit(f"{path}: case {case!r} missing design_notes array")
        runs = cfg.get("runs")
        if not isinstance(runs, dict) or not runs:
            raise SystemExit(f"{path}: case {case!r} missing [cases.{case}.runs]")
        unknown_roles = set(runs) - set(ROLES)
        if unknown_roles:
            raise SystemExit(
                f"{path}: case {case!r} has unknown role(s) {sorted(unknown_roles)}; "
                f"expected subset of {ROLES}"
            )
        for role, run_cfg in runs.items():
            if not isinstance(run_cfg, dict) or not isinstance(run_cfg.get("deck"), str):
                raise SystemExit(f"{path}: case {case!r} run {role!r} missing string 'deck'")
    return manifest


def resolve_deck(manifest_path: Path, run_cfg: dict) -> Path:
    return (manifest_path.parent / run_cfg["deck"]).resolve()


def case_roles(case_cfg: dict, requested_roles: list[str]) -> list[str]:
    """Roles both requested and defined for this case, canonical order. A
    requested role the case's manifest never defines is omitted here -- not
    applicable, not a missing run (see module docstring)."""
    defined = case_cfg["runs"]
    return [r for r in ROLES if r in requested_roles and r in defined]


# --------------------------------------------------------------------------
# CLI plumbing
# --------------------------------------------------------------------------

def parse_kv_list(items: list[str]) -> dict:
    out = {}
    for item in items:
        if "=" not in item:
            raise SystemExit(f"expected KEY=VALUE, got {item!r}")
        k, v = item.split("=", 1)
        out[k] = v
    return out


def _timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


# --------------------------------------------------------------------------
# Hardware / provenance
# --------------------------------------------------------------------------

def _nvidia_smi_gpu() -> dict:
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,uuid,driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"available": False, "error": str(exc)}
    if proc.returncode != 0 or not proc.stdout.strip():
        return {"available": False, "error": (proc.stderr or "nvidia-smi returned no output").strip()}
    fields = [f.strip() for f in proc.stdout.strip().splitlines()[0].split(",")]
    if len(fields) != 3:
        return {"available": False, "error": f"unexpected nvidia-smi output: {proc.stdout!r}"}
    model, uuid, driver = fields
    return {"available": True, "model": model, "uuid": uuid, "driver_version": driver}


def _cpu_model() -> str:
    """platform.processor() is often empty/bare-arch on Linux; prefer
    /proc/cpuinfo's model name when present."""
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        try:
            for line in cpuinfo.read_text().splitlines():
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
        except OSError:
            pass
    return platform.processor() or platform.machine()


def gather_hardware() -> dict:
    hw = {
        "cpu": _cpu_model(),
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "gpu": _nvidia_smi_gpu(),
        "thread_environment": {name: os.environ.get(name) for name in
                               ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
    }
    try:
        import cupy
        hw["cupy_version"] = cupy.__version__
        try:
            hw["cuda_runtime_version"] = cupy.cuda.runtime.runtimeGetVersion()
        except Exception as exc:  # noqa: BLE001 -- best-effort diagnostic only
            hw["cuda_runtime_version"] = None
            hw["cuda_runtime_error"] = str(exc)
    except ImportError:
        hw["cupy_version"] = None
        hw["cuda_runtime_version"] = None
    nvcc = os.environ.get("GPU_TDSE_NVCC", "nvcc")
    try:
        compiler = subprocess.run([nvcc, "--version"], capture_output=True, text=True, timeout=10)
        hw["cuda_compiler"] = {"command": nvcc, "returncode": compiler.returncode,
                               "version_output": compiler.stdout.strip(), "stderr": compiler.stderr.strip()}
    except (OSError, subprocess.TimeoutExpired) as exc:
        hw["cuda_compiler"] = {"command": nvcc, "error": str(exc)}
    return hw


def sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_tree(root: Path) -> str | None:
    if not root.is_dir():
        return None
    h = hashlib.sha256()
    for p in sorted(root.rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts and p.suffix not in {".pyc", ".pyo"}:
            h.update(p.relative_to(root).as_posix().encode())
            h.update((sha256_file(p) or "").encode())
    return h.hexdigest()


def gather_provenance(manifest_path: Path, deck_paths: dict[str, Path], references_dir: Path) -> dict:
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "manifest": {"path": str(manifest_path), "sha256": sha256_file(manifest_path)},
        "source_tree_sha256": sha256_tree(RELEASE_DIR / "src"),
        "qprop_references_sha256": sha256_tree(references_dir),
        "analysis_sources": {
            name: sha256_file(VALIDATION_DIR / name)
            for name in ("run_validation.py", "campaign_report.py", "accuracy_compare.py", "qprop_compare.py")
        },
        "decks": {
            key: {"path": str(deck), "sha256": sha256_file(deck)}
            for key, deck in sorted(deck_paths.items())
        },
    }


# --------------------------------------------------------------------------
# Per-run execution / reuse
# --------------------------------------------------------------------------

def _persist_run_meta(run_dir: Path, *, case: str, role: str, deck: Path, python: str,
                       wall: float | None, rc: int, started_at: str, finished_at: str,
                       execution: dict) -> None:
    if not run_dir.is_dir():
        return
    meta = {
        "case": case, "role": role, "deck": str(deck), "deck_sha256": sha256_file(deck),
        "python": python, "wall_seconds": wall, "returncode": rc,
        "started_at": started_at, "finished_at": finished_at,
        "execution": execution,
    }
    (run_dir / RUN_META_NAME).write_text(json.dumps(meta, indent=2) + "\n")


def _stream_run(cmd: list[str], cwd: Path, env: dict, log_path: Path) -> tuple[int, float]:
    """Streams cmd's combined stdout/stderr live to console and log_path,
    line by line -- a hung run stays observable rather than buffered."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    with log_path.open("w") as log_f:
        proc = subprocess.Popen(
            cmd, cwd=str(cwd), env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1,
            start_new_session=True,
        )
        try:
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                log_f.write(line)
                log_f.flush()
        except KeyboardInterrupt:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
            raise
        finally:
            proc.wait()
    return proc.returncode, time.perf_counter() - t0


def run_one(*, case: str, role: str, deck: Path, run_dir: Path, run_sh: Path, python: str,
            interrupted: list, execution: dict) -> dict:
    """Never invoked under --compare-only; refuses to overwrite an occupied
    output directory rather than silently reusing or clobbering it."""
    if run_dir.exists() and (not run_dir.is_dir() or any(run_dir.iterdir())):
        return {
            "output": str(run_dir), "deck": str(deck), "status": "FAILED",
            "wall_seconds": None,
            "error": f"output already exists and is non-empty: {run_dir}; "
                     "use --compare-only or a fresh --output-root",
        }
    log_path = run_dir.parent / "logs" / f"{role}.log"
    cmd = [str(run_sh), str(deck), "--workdir", str(run_dir)]
    env = {**os.environ, "PYTHON": python}
    print(f"\n=== [{case}.{role}] launching: {' '.join(cmd)}  (log: {log_path}) ===")
    started_at = datetime.now(timezone.utc).isoformat()
    try:
        rc, wall = _stream_run(cmd, RELEASE_DIR, env, log_path)
    except OSError as exc:
        return {"output": str(run_dir), "deck": str(deck), "status": "FAILED",
                "wall_seconds": None, "error": f"cannot launch run.sh: {exc}"}
    except KeyboardInterrupt:
        finished_at = datetime.now(timezone.utc).isoformat()
        _persist_run_meta(run_dir, case=case, role=role, deck=deck, python=python,
                           wall=None, rc=-1, started_at=started_at, finished_at=finished_at, execution=execution)
        interrupted.append(True)
        return {
            "output": str(run_dir), "deck": str(deck), "status": "FAILED",
            "wall_seconds": None, "error": "interrupted (SIGINT) before completion",
        }
    finished_at = datetime.now(timezone.utc).isoformat()
    _persist_run_meta(run_dir, case=case, role=role, deck=deck, python=python,
                       wall=wall, rc=rc, started_at=started_at, finished_at=finished_at, execution=execution)
    if rc != 0:
        return {
            "output": str(run_dir), "deck": str(deck), "status": "FAILED",
            "wall_seconds": wall, "error": f"run.sh exited {rc}; see {log_path}",
        }
    print(f"[{case}.{role}] completed in {wall:.1f}s wall")
    return {"output": str(run_dir), "deck": str(deck), "status": "RAN", "wall_seconds": wall}


def compare_only_entry(deck: Path, run_dir: Path, override: str | None) -> dict:
    effective_dir = Path(override).resolve() if override else run_dir
    if not effective_dir.is_dir() or not any(effective_dir.iterdir()):
        return {
            "output": str(effective_dir), "deck": str(deck), "status": "NOT_RUN",
            "wall_seconds": None,
            "error": f"--compare-only: no output at {effective_dir}",
        }
    entry = {"output": str(effective_dir), "deck": str(deck),
             "status": "AVAILABLE", "wall_seconds": None}
    meta_path = effective_dir / RUN_META_NAME
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text())
            if not isinstance(meta, dict):
                raise ValueError("run metadata must be an object")
            entry["run_metadata"] = meta
            wall = meta.get("wall_seconds")
            if type(wall) in (int, float) and math.isfinite(wall) and wall >= 0:
                entry["wall_seconds"] = wall
            if meta.get("returncode") != 0:
                entry.update(status="FAILED", error=f"recorded run exited {meta.get('returncode')}")
        except (OSError, ValueError) as exc:
            entry.update(status="FAILED", error=f"invalid run metadata: {exc}")
    return entry


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, default=VALIDATION_DIR / "campaign.toml",
                     help="path to the campaign manifest (default: validation/campaign.toml)")
    ap.add_argument("--cases", default=None,
                     help=f"comma-separated subset of {{{','.join(CASES)}}} (default: all 5)")
    ap.add_argument("--roles", default=",".join(ROLES),
                     help=f"comma-separated subset of {{{','.join(ROLES)}}} (default: all). "
                          "A role not defined for a given case in the manifest (e.g. hhg has "
                          "only 'parity') is not applicable for that case and is silently "
                          "skipped for it -- never reported as a missing or failed run.")
    ap.add_argument("--output-root", type=Path, default=None,
                     help="root directory for fresh run.sh outputs (default: a new "
                          "validation/hasta/campaign-<UTC timestamp>/ directory; "
                          "validation/hasta/ is gitignored, so raw run outputs are never "
                          "committed by default; never reuses a historical flat "
                          "validation/hasta/qprop_<case> path)")
    ap.add_argument("--report-dir", type=Path, default=None,
                     help="where report.json/report.md/plots are written (default: "
                          "validation/reports/<same campaign name as --output-root>, so a "
                          "report and its campaign outputs always pair up)")
    ap.add_argument("--run-sh", type=Path, default=RELEASE_DIR / "scripts" / "run.sh",
                     help="path to release/scripts/run.sh")
    ap.add_argument("--python", default=sys.executable, help="interpreter forwarded to run.sh")
    ap.add_argument("--compare-only", action="store_true",
                     help="never invoke run.sh; compare whatever output already exists at each "
                          "run's directory (or an explicit --run override). Never touches the GPU.")
    ap.add_argument("--run", action="append", default=[], metavar="CASE.ROLE=PATH",
                     help="--compare-only only: read CASE.ROLE from an existing directory other "
                          "than the computed default. Repeatable.")
    ap.add_argument("--list-queue", action="store_true",
                     help="print the case/role/deck/output-dir queue selected by --manifest/"
                          "--cases/--roles and exit; launches nothing, compares nothing, touches "
                          "no GPU.")
    ap.add_argument("--no-plots", action="store_true", help="skip plot generation in the report")
    args = ap.parse_args(argv)

    args.manifest = args.manifest.resolve()
    manifest = load_manifest(args.manifest)

    if args.cases is None:
        selected_cases = list(CASES)
    else:
        selected_cases = [c.strip() for c in args.cases.split(",") if c.strip()]
        if not selected_cases or len(selected_cases) != len(set(selected_cases)):
            ap.error("--cases must contain distinct case names")
        for c in selected_cases:
            if c not in CASES:
                ap.error(f"unknown case {c!r}; choose from {CASES}")

    requested_roles = [r.strip() for r in args.roles.split(",") if r.strip()]
    if not requested_roles or len(requested_roles) != len(set(requested_roles)):
        ap.error("--roles must contain distinct role names")
    for r in requested_roles:
        if r not in ROLES:
            ap.error(f"unknown role {r!r}; choose from {ROLES}")

    run_override = parse_kv_list(args.run)
    if run_override and not args.compare_only:
        ap.error("--run requires --compare-only")
    for key in run_override:
        if "." not in key:
            ap.error(f"--run key must be CASE.ROLE=PATH, got {key!r}")
        case_name, role_name = key.split(".", 1)
        if case_name not in selected_cases:
            ap.error(f"--run override for unselected case {case_name!r}")
        if role_name not in requested_roles:
            ap.error(f"--run override for unselected role {role_name!r}")

    args.run_sh = args.run_sh.resolve()

    ts = _timestamp()
    output_root = (args.output_root or (VALIDATION_DIR / "hasta" / f"campaign-{ts}")).resolve()
    campaign_name = output_root.name
    report_dir = (args.report_dir or (VALIDATION_DIR / "reports" / campaign_name)).resolve()

    if not args.compare_only and report_dir.exists() and any(report_dir.iterdir()):
        raise SystemExit(
            f"--report-dir already exists and is non-empty: {report_dir}; a fresh "
            "(non --compare-only) run never overwrites an existing report directory. Pass "
            "--compare-only to re-render into it, or choose a new --report-dir/--output-root."
        )

    # Resolve the case/role queue up front (also drives --list-queue).
    queue: list[tuple[str, str, Path]] = []
    not_applicable: list[tuple[str, str]] = []
    empty_selection: list[str] = []
    for case in selected_cases:
        case_cfg = manifest["cases"][case]
        applicable = case_roles(case_cfg, requested_roles)
        for r in requested_roles:
            if r not in case_cfg["runs"]:
                not_applicable.append((case, r))
        if not applicable:
            empty_selection.append(case)
        for role in applicable:
            deck = resolve_deck(args.manifest, case_cfg["runs"][role])
            queue.append((case, role, deck))
    for case in empty_selection:
        print(f"note: case {case!r} has no applicable role among --roles {requested_roles}; "
              "nothing will run or be reported for it", file=sys.stderr)

    if args.list_queue:
        print(f"# campaign queue (manifest={args.manifest}) -- no execution, no comparison, no GPU")
        print(f"# output_root would be: {output_root}")
        print(f"# report_dir would be: {report_dir}")
        for case, role, deck in queue:
            run_dir = output_root / case / role
            print(f"  {case:10s}.{role:11s} deck={deck}  output={run_dir}")
        for case, role in not_applicable:
            print(f"  {case:10s}.{role:11s} -- not applicable for this case "
                  "(not defined in manifest)")
        print(f"\n{len(queue)} run(s) queued across {len(selected_cases)} case(s).")
        return 0

    output_root.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    deck_paths = {f"{case}.{role}": deck for case, role, deck in queue}
    references_dir = VALIDATION_DIR / "references"
    report: dict = {
        "schema_version": 1,
        "execution_mode": "compare-only" if args.compare_only else "fresh",
        "hardware": gather_hardware(),
        "provenance": gather_provenance(args.manifest, deck_paths, references_dir),
        "cases": {
            case: {
                "observable": manifest["cases"][case]["observable"],
                "low_k_max": manifest["cases"][case].get("low_k_max"),
                "reference_status": manifest["cases"][case]["reference_status"],
                "design_notes": list(manifest["cases"][case]["design_notes"]),
                "runs": {},
                "comparisons": {},
                "plots": [],
            }
            for case in selected_cases
        },
    }
    report["hardware"]["scope"] = "report_generation_host" if args.compare_only else "execution_host"
    execution = {"hardware": report["hardware"], "provenance": report["provenance"]}

    state_path = report_dir / "campaign_state.json"

    def checkpoint() -> None:
        state_path.write_text(json.dumps(report, indent=2, sort_keys=False) + "\n")

    checkpoint()  # trace exists even if interrupted before the first run finishes

    interrupted: list = []
    n_launched = 0
    for case, role, deck in queue:
        run_dir = output_root / case / role
        if args.compare_only:
            entry = compare_only_entry(deck, run_dir, run_override.get(f"{case}.{role}"))
        else:
            entry = run_one(case=case, role=role, deck=deck, run_dir=run_dir,
                             run_sh=args.run_sh, python=args.python, interrupted=interrupted, execution=execution)
            n_launched += 1
        report["cases"][case]["runs"][role] = entry
        checkpoint()
        if interrupted:
            print(f"\ninterrupted -- partial state preserved at {state_path}", file=sys.stderr)
            return 130

    print(f"\n{len(queue)} run(s) in campaign queue; {n_launched} launched this invocation "
          f"({'compare-only' if args.compare_only else 'run+compare'})")

    try:
        import campaign_report
    except ImportError as exc:
        raise SystemExit(f"validation/campaign_report.py is required to build the report: {exc}")

    final = campaign_report.build_report(report, report_dir, no_plots=args.no_plots)

    n_bad = sum(
        1
        for case_report in final.get("cases", report["cases"]).values()
        for run_entry in case_report.get("runs", {}).values()
        if run_entry.get("status") not in ("RAN", "AVAILABLE")
    )
    comparison_failed = any(
        comparison.get("status") == "FAILED"
        for case_report in final.get("cases", {}).values()
        for comparison in case_report.get("comparisons", {}).values()
    )
    return 1 if n_bad or comparison_failed else 0


if __name__ == "__main__":
    sys.exit(main())
