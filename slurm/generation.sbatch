#!/bin/bash
#SBATCH --job-name=thesis-gen
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=36
#SBATCH --gpus=2
#SBATCH --constraint=scratch-node
#SBATCH --time=24:00:00
#SBATCH --signal=B:SIGTERM@120

# --output / --error are set by scripts/submit_snellius_pipeline.sh so logs
# land under $LOG_DIR.

set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-${THESIS_PROJECT_ROOT:-}}"
: "${PROJECT_ROOT:?Set PROJECT_ROOT to the persistent thesis_jailbreak path}"
CONFIG="${CONFIG:-${THESIS_CONFIG:-}}"
: "${CONFIG:?Set CONFIG to a config file such as $PROJECT_ROOT/configs/snellius_main.yaml}"
PROFILE="${PROFILE:-${THESIS_PROFILE:-}}"
: "${PROFILE:?Set PROFILE to main}"
RUN_ID="${RUN_ID:-${THESIS_RUN_ID:-}}"
: "${RUN_ID:?Set RUN_ID to the planned run identifier}"
THESIS_CLUSTER_ROOT="${THESIS_CLUSTER_ROOT:-/scratch-shared/$USER/thesis_jailbreak_cluster}"
LOG_DIR="${LOG_DIR:-$THESIS_CLUSTER_ROOT/logs}"
LOCK_FILE="${LOCK_FILE:-${THESIS_REQUIREMENTS:-$PROJECT_ROOT/requirements/snellius-2025-a100.lock}}"
CONDA_ENV_ROOT="${CONDA_ENV_ROOT-${THESIS_CONDA_ENV_ROOT-}}"
: "${CONDA_ENV_ROOT:?Set CONDA_ENV_ROOT or submit via scripts/submit_snellius_pipeline.sh}"
SHARD_ID="${SHARD_ID:-${SLURM_ARRAY_TASK_ID:?Set SHARD_ID or use a Slurm array job}}"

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
export TMPDIR="${TMPDIR:?TMPDIR should be provided by the scratch-node allocation}"
export TRITON_CACHE_DIR="$TMPDIR/triton"
export TORCHINDUCTOR_CACHE_DIR="$TMPDIR/inductor"
export XDG_CACHE_HOME="$TMPDIR/xdg"
mkdir -p "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$XDG_CACHE_HOME"

mkdir -p "$HF_HOME" "$HF_HUB_CACHE" "$HF_DATASETS_CACHE"

# Trap SIGTERM so we can flush JSONL writers, then force-kill stuck CUDA/Python workers.
TERM_GRACE_SECONDS="${TERM_GRACE_SECONDS:-30}"

terminate_python() {
  echo "[generation.sbatch] received SIGTERM, asking python to flush..." >&2
  if [[ -n "${PYTHON_PID:-}" ]]; then
    kill -TERM "$PYTHON_PID" 2>/dev/null || true
    for _ in $(seq 1 "$TERM_GRACE_SECONDS"); do
      if ! kill -0 "$PYTHON_PID" 2>/dev/null; then
        wait "$PYTHON_PID" 2>/dev/null || true
        exit 143
      fi
      sleep 1
    done
    echo "[generation.sbatch] python did not exit after ${TERM_GRACE_SECONDS}s; sending SIGKILL" >&2
    kill -KILL "$PYTHON_PID" 2>/dev/null || true
    wait "$PYTHON_PID" 2>/dev/null || true
  fi
  exit 143
}

trap terminate_python TERM

"$PYTHON_BIN" -m thesis_jailbreak.cli run-generation \
  "$CONFIG" "$PROFILE" --run-id "$RUN_ID" --shard-id "$SHARD_ID" &
PYTHON_PID=$!
wait "$PYTHON_PID"
