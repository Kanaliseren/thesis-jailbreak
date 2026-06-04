#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$PROJECT_ROOT/scripts/resolve_python.sh"
source "$PROJECT_ROOT/scripts/run_python_from_src.sh"
PYTHON_BIN="$(resolve_python "$PROJECT_ROOT")"
CONFIG="${1:?config path required}"
RUN_ID="${2:?run id required}"

run_src_python -m thesis_jailbreak.cli compute-metrics "$CONFIG" "$RUN_ID"
