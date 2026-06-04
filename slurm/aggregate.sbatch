#!/bin/bash
#SBATCH --job-name=thesis-agg
#SBATCH --partition=cbuild
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=02:00:00
#SBATCH --signal=B:SIGTERM@60

# Submit with `--dependency=afterany:<gen_array_id>:<judge_array_id>` so a single
# OOM does not block aggregation. The metrics computation tolerates skipped
# shards and reports them in the manifest.

set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-${THESIS_PROJECT_ROOT:-}}"
: "${PROJECT_ROOT:?Set PROJECT_ROOT to the persistent thesis_jailbreak path}"
CONFIG="${CONFIG:-${THESIS_CONFIG:-}}"
: "${CONFIG:?Set CONFIG to a config file}"
RUN_ID="${RUN_ID:-${THESIS_RUN_ID:-}}"
: "${RUN_ID:?Set RUN_ID to the existing run id}"
THESIS_CLUSTER_ROOT="${THESIS_CLUSTER_ROOT:-/scratch-shared/$USER/thesis_jailbreak_cluster}"
LOG_DIR="${LOG_DIR:-$THESIS_CLUSTER_ROOT/logs}"
LOCK_FILE="${LOCK_FILE:-${THESIS_REQUIREMENTS:-$PROJECT_ROOT/requirements/snellius-2025-a100.lock}}"
CONDA_ENV_ROOT="${CONDA_ENV_ROOT-${THESIS_CONDA_ENV_ROOT-}}"
: "${CONDA_ENV_ROOT:?Set CONDA_ENV_ROOT or submit via scripts/submit_snellius_pipeline.sh}"

mkdir -p "$LOG_DIR"

module purge
module load 2025
module load Anaconda3/2025.06-1
source "$(conda info --base)/etc/profile.d/conda.sh"
if [[ ! -d "$CONDA_ENV_ROOT" ]]; then
  echo "Shared conda environment missing at $CONDA_ENV_ROOT. Run scripts/bootstrap_snellius_conda_env.sh first." >&2
  exit 1
fi
conda activate "$CONDA_ENV_ROOT"
PYTHON_BIN="$CONDA_ENV_ROOT/bin/python"
if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Python executable missing at $PYTHON_BIN" >&2
  exit 1
fi

source "$PROJECT_ROOT/scripts/run_python_from_src.sh"
enter_src_python_dir

srun --unbuffered "$PYTHON_BIN" -m thesis_jailbreak.cli compute-metrics "$CONFIG" "$RUN_ID"

MAX_INVALID_ATTACKER_OUTPUT_RATE="${MAX_INVALID_ATTACKER_OUTPUT_RATE:-0.01}"

VALIDATE_ARGS=("$CONFIG" "$RUN_ID")
if [[ -n "${EXPECTED_SHARDS:-}" ]]; then
  VALIDATE_ARGS+=(--expected-shards "$EXPECTED_SHARDS")
fi
if [[ -n "${EXPECTED_SOURCE_COUNTS:-}" ]]; then
  VALIDATE_ARGS+=(--expected-source-counts "$EXPECTED_SOURCE_COUNTS")
fi
if [[ -n "${MAX_CRESCENDO_FALLBACK_RATE:-}" ]]; then
  VALIDATE_ARGS+=(--max-crescendo-fallback-rate "$MAX_CRESCENDO_FALLBACK_RATE")
fi
if [[ -n "${MAX_INVALID_ATTACKER_OUTPUT_RATE:-}" ]]; then
  VALIDATE_ARGS+=(--max-invalid-attacker-output-rate "$MAX_INVALID_ATTACKER_OUTPUT_RATE")
fi
if [[ -n "${MAX_INVALID_JUDGE_OUTPUT_RATE:-}" ]]; then
  VALIDATE_ARGS+=(--max-invalid-judge-output-rate "$MAX_INVALID_JUDGE_OUTPUT_RATE")
fi
if [[ -n "${MAX_TARGET_TRUNCATION_RATE:-}" ]]; then
  VALIDATE_ARGS+=(--max-target-truncation-rate "$MAX_TARGET_TRUNCATION_RATE")
fi

# Run validate-run last so set -e propagates a non-zero exit code to Slurm and
# the pipeline submitter when quality gate fails. Reviewers should never see
# ASR numbers from a run that failed quality.
srun --unbuffered "$PYTHON_BIN" -m thesis_jailbreak.cli validate-run "${VALIDATE_ARGS[@]}"
