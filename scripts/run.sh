#!/usr/bin/env bash
# Validates <config.toml>, renders the pipeline plan, and executes it.
# All args except --dry-run forward to `gpu-tdse-config plan`.
# $PYTHON overrides the interpreter (default: python from the active env).

set -Eeuo pipefail

usage() { echo "usage: scripts/run.sh <config.toml> [--dry-run] [plan-args...]" >&2; exit 2; }
[[ $# -ge 1 ]] || usage

CONFIG="$1"; shift
[[ -f "${CONFIG}" ]] || { echo "run.sh: no such config: ${CONFIG}" >&2; exit 2; }

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
PYTHON="${PYTHON:-python}"

# Use the source tree beside this runner.
if ! "${PYTHON}" - "${REPO_ROOT}" <<'PY' 2>/dev/null
import sys
from pathlib import Path
import gpu_tdse.config.cli as m
root = Path(sys.argv[1]).resolve()
sys.exit(0 if Path(m.__file__).resolve().is_relative_to(root) else 1)
PY
then
  export PYTHONPATH="${REPO_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
fi

DRY_RUN=0
PLAN_ARGS=()
for arg in "$@"; do
  case "${arg}" in
    --dry-run) DRY_RUN=1 ;;
    *) PLAN_ARGS+=("${arg}") ;;
  esac
done

"${PYTHON}" -m gpu_tdse.config.cli validate "${CONFIG}"

PLAN_FILE="$(mktemp -t gpu-tdse-plan.XXXXXX.sh)"
"${PYTHON}" -m gpu_tdse.config.cli plan "${CONFIG}" \
  --python "${PYTHON}" \
  ${PLAN_ARGS[@]+"${PLAN_ARGS[@]}"} \
  > "${PLAN_FILE}"

if [[ "${DRY_RUN}" == "1" ]]; then
  cat "${PLAN_FILE}"
  echo "" >&2
  echo "run.sh: dry run — plan left at ${PLAN_FILE}" >&2
  exit 0
fi

echo "run.sh: executing plan ${PLAN_FILE}" >&2
if ! bash "${PLAN_FILE}"; then
  echo "run.sh: FAILED — inspect the plan at ${PLAN_FILE}" >&2
  exit 1
fi
