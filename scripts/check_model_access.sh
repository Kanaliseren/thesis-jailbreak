#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$PROJECT_ROOT/scripts/resolve_python.sh"
source "$PROJECT_ROOT/scripts/run_python_from_src.sh"
PYTHON_BIN="$(resolve_python "$PROJECT_ROOT")"
CONFIG="${1:?config path required}"
PROFILE="${2:?profile required}"

run_src_python -m thesis_jailbreak.cli check-model-access "$CONFIG" "$PROFILE"
