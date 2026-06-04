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
ARRAY_CONCURRENCY="${ARRAY_CONCURRENCY:-4}"
THESIS_CLUSTER_ROOT="${THESIS_CLUSTER_ROOT:-/scratch-shared/$USER/thesis_jailbreak_cluster}"
LOG_DIR="${LOG_DIR:-$THESIS_CLUSTER_ROOT/logs}"
LOCK_FILE="${LOCK_FILE:-${THESIS_REQUIREMENTS:-$PROJECT_ROOT/requirements/snellius-2025-a100.lock}}"
CONDA_ENV_ROOT="${CONDA_ENV_ROOT-${THESIS_CONDA_ENV_ROOT-$THESIS_CLUSTER_ROOT/conda/a100-default}}"
SUBMIT_AGGREGATE="${SUBMIT_AGGREGATE:-1}"
MAX_RECORDS="${MAX_RECORDS:-}"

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

PLAN_META_FILE="$(mktemp)"
run_src_python - "$CONFIG_ABS" "$RUN_ID" > "$PLAN_META_FILE" <<'PY'
import json
from pathlib import Path
import sys

from thesis_jailbreak.config import load_experiment_config, resolve_path

config, config_file = load_experiment_config(Path(sys.argv[1]))
run_id = sys.argv[2]
plan_path = resolve_path(config_file, config.output_root) / run_id / "generation_shards.jsonl"
if not plan_path.exists():
    raise SystemExit(f"Existing generation shard plan missing: {plan_path}")
with plan_path.open("r", encoding="utf-8") as handle:
    rows = [json.loads(line) for line in handle if line.strip()]
print(plan_path)
print(len(rows))
PY

PLAN_PATH="$(sed -n '1p' "$PLAN_META_FILE")"
SHARD_COUNT="$(sed -n '2p' "$PLAN_META_FILE")"
rm -f "$PLAN_META_FILE"
if [[ "$SHARD_COUNT" -le 0 ]]; then
  echo "No generation shards planned at $PLAN_PATH" >&2
  exit 1
fi

ARRAY_SPEC="0-$((SHARD_COUNT - 1))%${ARRAY_CONCURRENCY}"
CONFIG="$CONFIG_ABS"
LOCK_FILE="$LOCK_FILE_ABS"
export PROJECT_ROOT CONFIG RUN_ID THESIS_CLUSTER_ROOT LOCK_FILE CONDA_ENV_ROOT LOG_DIR

EXPORT_VARS="ALL,PROJECT_ROOT,CONFIG,RUN_ID,THESIS_CLUSTER_ROOT,LOCK_FILE,CONDA_ENV_ROOT,LOG_DIR"
if [[ -n "$MAX_RECORDS" ]]; then
  export MAX_RECORDS
  EXPORT_VARS="$EXPORT_VARS,MAX_RECORDS"
fi

WILDGUARD_JOB="$(sbatch --parsable \
  --array="$ARRAY_SPEC" \
  --output="$LOG_DIR/wildguard_posthoc_%A_%a.out" \
  --error="$LOG_DIR/wildguard_posthoc_%A_%a.err" \
  --export="$EXPORT_VARS" \
  "$PROJECT_ROOT/slurm/wildguard_posthoc.sbatch")"
echo "Existing planned shards: $SHARD_COUNT ($PLAN_PATH)"
echo "WildGuard post hoc job: $WILDGUARD_JOB"

if [[ "$SUBMIT_AGGREGATE" == "1" ]]; then
  AGGREGATE_WRAP='set -euo pipefail; module purge; module load 2025; module load Anaconda3/2025.06-1; source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate "$CONDA_ENV_ROOT"; PYTHON_BIN="$CONDA_ENV_ROOT/bin/python"; source "$PROJECT_ROOT/scripts/run_python_from_src.sh"; run_src_python -m thesis_jailbreak.cli compute-wildguard-comparison "$CONFIG" "$RUN_ID"'
  AGGREGATE_JOB="$(sbatch --parsable \
    --partition=cbuild \
    --nodes=1 \
    --ntasks=1 \
    --cpus-per-task=4 \
    --time=01:00:00 \
    --dependency="afterok:${WILDGUARD_JOB}" \
    --output="$LOG_DIR/wildguard_compare_%j.out" \
    --error="$LOG_DIR/wildguard_compare_%j.err" \
    --export="$EXPORT_VARS" \
    --wrap="$AGGREGATE_WRAP")"
  echo "WildGuard comparison job: $AGGREGATE_JOB"
else
  echo "WildGuard comparison not submitted. Run:"
  echo "  PYTHONPATH=src python -m thesis_jailbreak.cli compute-wildguard-comparison $CONFIG $RUN_ID"
fi
