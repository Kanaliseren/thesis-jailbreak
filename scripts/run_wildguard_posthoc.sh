#!/usr/bin/env bash
set -euo pipefail

if [[ "$#" -lt 2 || "$#" -gt 4 ]]; then
  echo "Usage: $0 CONFIG RUN_ID [SHARD_ID] [MAX_RECORDS]" >&2
  exit 2
fi

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$PROJECT_ROOT/scripts/resolve_python.sh"
source "$PROJECT_ROOT/scripts/run_python_from_src.sh"
PYTHON_BIN="$(resolve_python "$PROJECT_ROOT")"
CONFIG="$1"
RUN_ID="$2"
SHARD_ID="${3:-local}"
MAX_RECORDS="${4:-}"

WILDGUARD_ARGS=("$CONFIG" "$RUN_ID" --shard-id "$SHARD_ID")
if [[ -n "$MAX_RECORDS" ]]; then
  WILDGUARD_ARGS+=(--max-records "$MAX_RECORDS")
fi

run_src_python -m thesis_jailbreak.cli run-wildguard-posthoc "${WILDGUARD_ARGS[@]}"
