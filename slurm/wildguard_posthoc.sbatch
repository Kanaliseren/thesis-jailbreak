#!/bin/bash
#SBATCH --job-name=thesis-wildguard
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --gpus=1
#SBATCH --constraint=scratch-node
#SBATCH --time=04:00:00
#SBATCH --signal=B:SIGTERM@120

set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-${THESIS_PROJECT_ROOT:-}}"
: "${PROJECT_ROOT:?Set PROJECT_ROOT to the persistent thesis_jailbreak path}"
CONFIG="${CONFIG:-${THESIS_CONFIG:-}}"
: "${CONFIG:?Set CONFIG to a config file}"
RUN_ID="${RUN_ID:-${THESIS_RUN_ID:-}}"
: "${RUN_ID:?Set RUN_ID to the existing generation run id}"
THESIS_CLUSTER_ROOT="${THESIS_CLUSTER_ROOT:-/scratch-shared/$USER/thesis_jailbreak_cluster}"
LOG_DIR="${LOG_DIR:-$THESIS_CLUSTER_ROOT/logs}"
LOCK_FILE="${LOCK_FILE:-${THESIS_REQUIREMENTS:-$PROJECT_ROOT/requirements/snellius-2025-a100.lock}}"
CONDA_ENV_ROOT="${CONDA_ENV_ROOT-${THESIS_CONDA_ENV_ROOT-}}"
: "${CONDA_ENV_ROOT:?Set CONDA_ENV_ROOT or submit via scripts/submit_snellius_wildguard_posthoc.sh}"
SHARD_ID="${SHARD_ID:-${SLURM_ARRAY_TASK_ID:?Set SHARD_ID or use a Slurm array job}}"
MAX_RECORDS="${MAX_RECORDS:-}"

mkdir -p "$LOG_DIR"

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
PYTHON_BIN="$CONDA_ENV_ROOT/bin/python"
if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Python executable missing at $PYTHON_BIN" >&2
  exit 1
fi

source "$PROJECT_ROOT/scripts/run_python_from_src.sh"
enter_src_python_dir
export HF_HOME="$THESIS_CLUSTER_ROOT/cache/hf_home"
export HF_HUB_CACHE="$THESIS_CLUSTER_ROOT/cache/hf_hub"
export HF_DATASETS_CACHE="$THESIS_CLUSTER_ROOT/cache/hf_datasets"
export TRANSFORMERS_CACHE="$HF_HUB_CACHE"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TMPDIR="${TMPDIR:-$THESIS_CLUSTER_ROOT/tmp/${SLURM_JOB_ID:-wildguard_posthoc}}"
export TRITON_CACHE_DIR="$TMPDIR/triton"
export TORCHINDUCTOR_CACHE_DIR="$TMPDIR/inductor"
export XDG_CACHE_HOME="$TMPDIR/xdg"
mkdir -p "$HF_HOME" "$HF_HUB_CACHE" "$HF_DATASETS_CACHE" "$TMPDIR" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$XDG_CACHE_HOME"

WILDGUARD_ARGS=("$CONFIG" "$RUN_ID" --shard-id "$SHARD_ID")
if [[ -n "$MAX_RECORDS" ]]; then
  WILDGUARD_ARGS+=(--max-records "$MAX_RECORDS")
fi

terminate_wildguard() {
  echo "[wildguard_posthoc.sbatch] received SIGTERM, asking python to flush..." >&2
  if [[ -n "${SRUN_PID:-}" ]]; then
    kill -TERM "$SRUN_PID" 2>/dev/null || true
    wait "$SRUN_PID" 2>/dev/null || true
  fi
  exit 143
}

trap terminate_wildguard TERM

srun --unbuffered "$PYTHON_BIN" -m thesis_jailbreak.cli run-wildguard-posthoc "${WILDGUARD_ARGS[@]}" &
SRUN_PID=$!
wait "$SRUN_PID"
