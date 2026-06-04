#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$PROJECT_ROOT/scripts/resolve_python.sh"
source "$PROJECT_ROOT/scripts/run_python_from_src.sh"
PYTHON_BIN="$(resolve_python "$PROJECT_ROOT")"
CONFIG="${1:?config path required}"
RUN_ID="${2:?run id required}"
SHARD_ID="${3:-local}"
JUDGE_NAME="${JUDGE_NAME:-llamaguard3}"

run_src_python -m thesis_jailbreak.cli run-judge "$CONFIG" "$RUN_ID" --shard-id "$SHARD_ID" --judge "$JUDGE_NAME"
