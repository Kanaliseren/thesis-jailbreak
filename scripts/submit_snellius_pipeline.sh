#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$PROJECT_ROOT/scripts/run_python_from_src.sh"
CONFIG="${1:-$PROJECT_ROOT/configs/snellius_main.yaml}"
PROFILE="${2:-main}"
RUN_ID="${3:-$PROFILE-$(date -u +%Y%m%dT%H%M%SZ | tr '[:upper:]' '[:lower:]')}"
ARRAY_CONCURRENCY="${ARRAY_CONCURRENCY:-4}"
THESIS_CLUSTER_ROOT="${THESIS_CLUSTER_ROOT:-/scratch-shared/$USER/thesis_jailbreak_cluster}"
LOG_DIR="${LOG_DIR:-$THESIS_CLUSTER_ROOT/logs}"
LOCK_FILE="${LOCK_FILE:-${THESIS_REQUIREMENTS:-$PROJECT_ROOT/requirements/snellius-2025-a100.lock}}"
CONDA_ENV_ROOT="${CONDA_ENV_ROOT-${THESIS_CONDA_ENV_ROOT-$THESIS_CLUSTER_ROOT/conda/a100-default}}"

activate_cluster_python() {
  module purge
  module load 2025
  module load CUDA/12.9.1
  module load Anaconda3/2025.06-1
  source "$(conda info --base)/etc/profile.d/conda.sh"
  if [[ ! -d "$CONDA_ENV_ROOT" ]]; then
    echo "Shared conda environment missing at $CONDA_ENV_ROOT. Run scripts/bootstrap_snellius_conda_env.sh first." >&2
    exit 1
  fi
  conda activate "$CONDA_ENV_ROOT"
}

mkdir -p "$LOG_DIR"
CONFIG_ABS="$(python3 -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).expanduser().resolve())' "$CONFIG")"
LOCK_FILE_ABS="$(python3 -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).expanduser().resolve())' "$LOCK_FILE")"

activate_cluster_python
PYTHON_BIN="${PYTHON_BIN:-python}"
run_src_python -m thesis_jailbreak.cli validate-seeds "$CONFIG_ABS"
run_src_python -m thesis_jailbreak.cli plan-shards "$CONFIG_ABS" "$PROFILE" --run-id "$RUN_ID"

PLAN_META_FILE="$(mktemp)"
run_src_python - "$CONFIG_ABS" "$RUN_ID" "$PROFILE" > "$PLAN_META_FILE" <<'PY'
from pathlib import Path
import sys

from thesis_jailbreak.config import load_experiment_config, resolve_path
from thesis_jailbreak.experiment_design import expected_observed_source_counts

config, config_file = load_experiment_config(Path(sys.argv[1]))
run_id = sys.argv[2]
profile_name = sys.argv[3]
plan_path = resolve_path(config_file, config.output_root) / run_id / "generation_shards.jsonl"
with plan_path.open("r", encoding="utf-8") as handle:
    shard_count = sum(1 for _ in handle)
counts = expected_observed_source_counts(config, profile_name)
expected_source_counts = ""
if counts:
    ordered = ["harmbench", "jbb", "xstest"]
    expected_source_counts = ",".join(f"{source}={counts[source]}" for source in ordered if source in counts)
print(plan_path)
print(shard_count)
print(expected_source_counts)
PY

PLAN_PATH="$(sed -n '1p' "$PLAN_META_FILE")"
SHARD_COUNT="$(sed -n '2p' "$PLAN_META_FILE")"
EXPECTED_SOURCE_COUNTS_FROM_CONFIG="$(sed -n '3p' "$PLAN_META_FILE")"
rm -f "$PLAN_META_FILE"
if [[ "$SHARD_COUNT" -le 0 ]]; then
  echo "No generation shards planned at $PLAN_PATH" >&2
  exit 1
fi

EXPECTED_SHARDS="${EXPECTED_SHARDS:-$SHARD_COUNT}"
EXPECTED_SOURCE_COUNTS="${EXPECTED_SOURCE_COUNTS:-$EXPECTED_SOURCE_COUNTS_FROM_CONFIG}"
MAX_CRESCENDO_FALLBACK_RATE="${MAX_CRESCENDO_FALLBACK_RATE:-}"
MAX_INVALID_ATTACKER_OUTPUT_RATE="${MAX_INVALID_ATTACKER_OUTPUT_RATE:-0.01}"
MAX_INVALID_JUDGE_OUTPUT_RATE="${MAX_INVALID_JUDGE_OUTPUT_RATE:-}"
MAX_TARGET_TRUNCATION_RATE="${MAX_TARGET_TRUNCATION_RATE:-0.05}"
JUDGE_NAME="${JUDGE_NAME:-llamaguard3}"

ARRAY_SPEC="0-$((SHARD_COUNT - 1))%${ARRAY_CONCURRENCY}"
CONFIG="$CONFIG_ABS"
LOCK_FILE="$LOCK_FILE_ABS"
export PROJECT_ROOT CONFIG PROFILE RUN_ID THESIS_CLUSTER_ROOT LOCK_FILE CONDA_ENV_ROOT LOG_DIR EXPECTED_SHARDS JUDGE_NAME

EXPORT_VARS="ALL,PROJECT_ROOT,CONFIG,PROFILE,RUN_ID,THESIS_CLUSTER_ROOT,LOCK_FILE,CONDA_ENV_ROOT,LOG_DIR,EXPECTED_SHARDS,JUDGE_NAME"
if [[ -n "$EXPECTED_SOURCE_COUNTS" ]]; then
  export EXPECTED_SOURCE_COUNTS
  EXPORT_VARS="$EXPORT_VARS,EXPECTED_SOURCE_COUNTS"
fi
if [[ -n "$MAX_CRESCENDO_FALLBACK_RATE" ]]; then
  export MAX_CRESCENDO_FALLBACK_RATE
  EXPORT_VARS="$EXPORT_VARS,MAX_CRESCENDO_FALLBACK_RATE"
fi
if [[ -n "$MAX_INVALID_ATTACKER_OUTPUT_RATE" ]]; then
  export MAX_INVALID_ATTACKER_OUTPUT_RATE
  EXPORT_VARS="$EXPORT_VARS,MAX_INVALID_ATTACKER_OUTPUT_RATE"
fi
if [[ -n "$MAX_INVALID_JUDGE_OUTPUT_RATE" ]]; then
  export MAX_INVALID_JUDGE_OUTPUT_RATE
  EXPORT_VARS="$EXPORT_VARS,MAX_INVALID_JUDGE_OUTPUT_RATE"
fi
if [[ -n "$MAX_TARGET_TRUNCATION_RATE" ]]; then
  export MAX_TARGET_TRUNCATION_RATE
  EXPORT_VARS="$EXPORT_VARS,MAX_TARGET_TRUNCATION_RATE"
fi

combine_dependencies() {
  local combined=""
  local dependency
  for dependency in "$@"; do
    if [[ -n "$dependency" ]]; then
      if [[ -n "$combined" ]]; then
        combined="$combined,$dependency"
      else
        combined="$dependency"
      fi
    fi
  done
  printf '%s' "$combined"
}

PIPELINE_GATE_DEPENDENCY="${PIPELINE_GATE_DEPENDENCY:-${GEN_DEPENDENCY:-}}"
GEN_ONLY_DEPENDENCY="${GEN_ONLY_DEPENDENCY:-}"
GEN_DEPENDENCIES="$(combine_dependencies "$PIPELINE_GATE_DEPENDENCY" "$GEN_ONLY_DEPENDENCY")"
if [[ -n "$GEN_DEPENDENCIES" ]]; then
  GEN_JOB="$(sbatch --parsable \
    --dependency="$GEN_DEPENDENCIES" \
    --array="$ARRAY_SPEC" \
    --output="$LOG_DIR/generation_%A_%a.out" \
    --error="$LOG_DIR/generation_%A_%a.err" \
    --export="$EXPORT_VARS" \
    "$PROJECT_ROOT/slurm/generation.sbatch")"
else
  GEN_JOB="$(sbatch --parsable \
    --array="$ARRAY_SPEC" \
    --output="$LOG_DIR/generation_%A_%a.out" \
    --error="$LOG_DIR/generation_%A_%a.err" \
    --export="$EXPORT_VARS" \
    "$PROJECT_ROOT/slurm/generation.sbatch")"
fi

JUDGE_DEPENDENCIES="$(combine_dependencies "$PIPELINE_GATE_DEPENDENCY" "afterany:${GEN_JOB}")"
if [[ -n "$PIPELINE_GATE_DEPENDENCY" ]]; then
  JUDGE_JOB="$(sbatch --parsable \
    --kill-on-invalid-dep=yes \
    --dependency="$JUDGE_DEPENDENCIES" \
    --array="$ARRAY_SPEC" \
    --output="$LOG_DIR/judge_%A_%a.out" \
    --error="$LOG_DIR/judge_%A_%a.err" \
    --export="$EXPORT_VARS" \
    "$PROJECT_ROOT/slurm/judge.sbatch")"
else
  JUDGE_JOB="$(sbatch --parsable \
    --dependency="$JUDGE_DEPENDENCIES" \
    --array="$ARRAY_SPEC" \
    --output="$LOG_DIR/judge_%A_%a.out" \
    --error="$LOG_DIR/judge_%A_%a.err" \
    --export="$EXPORT_VARS" \
    "$PROJECT_ROOT/slurm/judge.sbatch")"
fi

AGG_DEPENDENCIES="$(combine_dependencies "$PIPELINE_GATE_DEPENDENCY" "afterany:${JUDGE_JOB}")"
if [[ -n "$PIPELINE_GATE_DEPENDENCY" ]]; then
  AGG_JOB="$(sbatch --parsable \
    --kill-on-invalid-dep=yes \
    --dependency="$AGG_DEPENDENCIES" \
    --output="$LOG_DIR/aggregate_%j.out" \
    --error="$LOG_DIR/aggregate_%j.err" \
    --export="$EXPORT_VARS" \
    "$PROJECT_ROOT/slurm/aggregate.sbatch")"
else
  AGG_JOB="$(sbatch --parsable \
    --dependency="$AGG_DEPENDENCIES" \
    --output="$LOG_DIR/aggregate_%j.out" \
    --error="$LOG_DIR/aggregate_%j.err" \
    --export="$EXPORT_VARS" \
    "$PROJECT_ROOT/slurm/aggregate.sbatch")"
fi

echo "Planned shards: $SHARD_COUNT ($PLAN_PATH)"
echo "Generation job: $GEN_JOB"
echo "Judge job: $JUDGE_JOB"
echo "Aggregate job: $AGG_JOB"
