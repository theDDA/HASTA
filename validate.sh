#!/usr/bin/env bash
# Run the fixed five-case HASTA validation campaign (see validation/campaign.toml).
set -Eeuo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-python}"
exec "${PYTHON}" "${SCRIPT_DIR}/validation/run_validation.py" "$@"
