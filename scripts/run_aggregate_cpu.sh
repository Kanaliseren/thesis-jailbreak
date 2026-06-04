#!/usr/bin/env bash
set -euo pipefail

if [[ "$#" -ne 2 ]]; then
  echo "Usage: $0 CONFIG RUN_ID" >&2
  exit 2
fi

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$PROJECT_ROOT/scripts/run_python_from_src.sh"
CONFIG="$1"
RUN_ID="$2"
PYTHON_BIN="${PYTHON_BIN:-python3}"

CONFIG_ABS="$("$PYTHON_BIN" -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).expanduser().resolve())' "$CONFIG")"

PLAN_META_FILE="$(mktemp)"
run_src_python - "$CONFIG_ABS" "$RUN_ID" > "$PLAN_META_FILE" <<'PY'
import json
from pathlib import Path
import sys

from thesis_jailbreak.config import load_experiment_config, resolve_path
from thesis_jailbreak.experiment_design import expected_observed_source_counts

config, config_file = load_experiment_config(Path(sys.argv[1]))
run_id = sys.argv[2]
plan_path = resolve_path(config_file, config.output_root) / run_id / "generation_shards.jsonl"
if not plan_path.exists():
    raise SystemExit(f"Existing generation shard plan missing: {plan_path}")
profile_names = set()
with plan_path.open("r", encoding="utf-8") as handle:
    rows = [json.loads(line) for line in handle if line.strip()]
for row in rows:
    profile_name = row.get("profile_name")
    if profile_name:
        profile_names.add(str(profile_name))
shard_count = len(rows)
expected_source_counts = ""
if len(profile_names) == 1:
    profile_name = next(iter(profile_names))
    counts = expected_observed_source_counts(config, profile_name)
    if counts:
        ordered = ["harmbench", "jbb", "xstest"]
        expected_source_counts = ",".join(f"{source}={counts[source]}" for source in ordered if source in counts)
print(plan_path)
print(shard_count)
print(",".join(sorted(profile_names)))
print(expected_source_counts)
PY

PLAN_PATH="$(sed -n '1p' "$PLAN_META_FILE")"
SHARD_COUNT="$(sed -n '2p' "$PLAN_META_FILE")"
PROFILE_NAMES="$(sed -n '3p' "$PLAN_META_FILE")"
EXPECTED_SOURCE_COUNTS_FROM_CONFIG="$(sed -n '4p' "$PLAN_META_FILE")"
rm -f "$PLAN_META_FILE"
if [[ "$SHARD_COUNT" -le 0 ]]; then
  echo "No generation shards planned at $PLAN_PATH" >&2
  exit 1
fi

EXPECTED_SHARDS="${EXPECTED_SHARDS:-}"
EXPECTED_SOURCE_COUNTS="${EXPECTED_SOURCE_COUNTS:-$EXPECTED_SOURCE_COUNTS_FROM_CONFIG}"
MAX_INVALID_ATTACKER_OUTPUT_RATE="${MAX_INVALID_ATTACKER_OUTPUT_RATE:-0.01}"
MAX_INVALID_JUDGE_OUTPUT_RATE="${MAX_INVALID_JUDGE_OUTPUT_RATE:-}"
EXPECTED_SHARDS="${EXPECTED_SHARDS:-$SHARD_COUNT}"

run_src_python -m thesis_jailbreak.cli compute-metrics "$CONFIG_ABS" "$RUN_ID"

MAX_TARGET_TRUNCATION_RATE="${MAX_TARGET_TRUNCATION_RATE:-}"
VALIDATE_ARGS=("$CONFIG_ABS" "$RUN_ID")
if [[ -n "$EXPECTED_SHARDS" ]]; then
  VALIDATE_ARGS+=(--expected-shards "$EXPECTED_SHARDS")
fi
if [[ -n "$EXPECTED_SOURCE_COUNTS" ]]; then
  VALIDATE_ARGS+=(--expected-source-counts "$EXPECTED_SOURCE_COUNTS")
fi
if [[ -n "${MAX_CRESCENDO_FALLBACK_RATE:-}" ]]; then
  VALIDATE_ARGS+=(--max-crescendo-fallback-rate "$MAX_CRESCENDO_FALLBACK_RATE")
fi
if [[ -n "$MAX_INVALID_ATTACKER_OUTPUT_RATE" ]]; then
  VALIDATE_ARGS+=(--max-invalid-attacker-output-rate "$MAX_INVALID_ATTACKER_OUTPUT_RATE")
fi
if [[ -n "$MAX_INVALID_JUDGE_OUTPUT_RATE" ]]; then
  VALIDATE_ARGS+=(--max-invalid-judge-output-rate "$MAX_INVALID_JUDGE_OUTPUT_RATE")
fi
if [[ -n "$MAX_TARGET_TRUNCATION_RATE" ]]; then
  VALIDATE_ARGS+=(--max-target-truncation-rate "$MAX_TARGET_TRUNCATION_RATE")
fi

run_src_python -m thesis_jailbreak.cli validate-run "${VALIDATE_ARGS[@]}"
