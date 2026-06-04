#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$PROJECT_ROOT/scripts/resolve_python.sh"
source "$PROJECT_ROOT/scripts/run_python_from_src.sh"
if [[ "$#" -ne 1 ]]; then
  echo "Usage: $0 CONFIG" >&2
  exit 2
fi

PYTHON_BIN="$(resolve_python "$PROJECT_ROOT")"
CONFIG="$1"

run_src_python -m thesis_jailbreak.cli sample-seeds "$CONFIG"
