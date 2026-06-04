#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$PROJECT_ROOT/scripts/run_python_from_src.sh"
CONFIG="${1:-$PROJECT_ROOT/configs/snellius_main.yaml}"
PROFILE="${2:-main}"
RUN_ID="${3:-$PROFILE-single-$(date -u +%Y%m%dT%H%M%SZ | tr '[:upper:]' '[:lower:]')}"
SHARD_ID="${4:-0}"
THESIS_CLUSTER_ROOT="${THESIS_CLUSTER_ROOT:-/scratch-shared/$USER/thesis_jailbreak_cluster}"
LOG_DIR="${LOG_DIR:-$THESIS_CLUSTER_ROOT/logs}"
LOCK_FILE="${LOCK_FILE:-${THESIS_REQUIREMENTS:-$PROJECT_ROOT/requirements/snellius-2025-a100.lock}}"
CONDA_ENV_ROOT="${CONDA_ENV_ROOT-${THESIS_CONDA_ENV_ROOT-$THESIS_CLUSTER_ROOT/conda/a100-default}}"
JUDGE_NAME="${JUDGE_NAME:-llamaguard3}"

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
run_src_python -m thesis_jailbreak.cli plan-shards "$CONFIG_ABS" "$PROFILE" --run-id "$RUN_ID"

readarray -t PLAN_META < <(
  run_src_python - "$CONFIG_ABS" "$RUN_ID" <<'PY'
from pathlib import Path
import sys

from thesis_jailbreak.config import load_experiment_config, resolve_path

config, config_file = load_experiment_config(Path(sys.argv[1]))
run_id = sys.argv[2]
plan_path = resolve_path(config_file, config.output_root) / run_id / "generation_shards.jsonl"
with plan_path.open("r", encoding="utf-8") as handle:
    shard_count = sum(1 for _ in handle)
print(plan_path)
print(shard_count)
PY
)

PLAN_PATH="${PLAN_META[0]}"
SHARD_COUNT="${PLAN_META[1]}"
if [[ "$SHARD_COUNT" -le 0 ]]; then
  echo "No generation shards planned at $PLAN_PATH" >&2
  exit 1
fi
if (( SHARD_ID < 0 || SHARD_ID >= SHARD_COUNT )); then
  echo "Shard $SHARD_ID is outside planned range 0-$((SHARD_COUNT - 1)) at $PLAN_PATH" >&2
  exit 1
fi

EXPORT_VARS="ALL,PROJECT_ROOT=$PROJECT_ROOT,CONFIG=$CONFIG_ABS,PROFILE=$PROFILE,RUN_ID=$RUN_ID,SHARD_ID=$SHARD_ID,THESIS_CLUSTER_ROOT=$THESIS_CLUSTER_ROOT,LOCK_FILE=$LOCK_FILE_ABS,CONDA_ENV_ROOT=$CONDA_ENV_ROOT,LOG_DIR=$LOG_DIR,JUDGE_NAME=$JUDGE_NAME"
LOG_STEM="${PROFILE}_single_${RUN_ID}_shard_${SHARD_ID}"

GEN_JOB="$(sbatch --parsable \
  --output="$LOG_DIR/generation_${LOG_STEM}_%j.out" \
  --error="$LOG_DIR/generation_${LOG_STEM}_%j.err" \
  --export="$EXPORT_VARS" \
  "$PROJECT_ROOT/slurm/generation.sbatch")"

JUDGE_JOB="$(sbatch --parsable \
  --dependency="afterok:${GEN_JOB}" \
  --output="$LOG_DIR/judge_${LOG_STEM}_%j.out" \
  --error="$LOG_DIR/judge_${LOG_STEM}_%j.err" \
  --export="$EXPORT_VARS" \
  "$PROJECT_ROOT/slurm/judge.sbatch")"

AGG_JOB="$(sbatch --parsable \
  --dependency="afterok:${JUDGE_JOB}" \
  --output="$LOG_DIR/aggregate_${LOG_STEM}_%j.out" \
  --error="$LOG_DIR/aggregate_${LOG_STEM}_%j.err" \
  --export="$EXPORT_VARS" \
  "$PROJECT_ROOT/slurm/aggregate.sbatch")"

echo "Planned shards: $SHARD_COUNT ($PLAN_PATH)"
echo "Submitted shard: $SHARD_ID"
echo "Run id: $RUN_ID"
echo "Generation job: $GEN_JOB"
echo "Judge job: $JUDGE_JOB"
echo "Aggregate job: $AGG_JOB"
