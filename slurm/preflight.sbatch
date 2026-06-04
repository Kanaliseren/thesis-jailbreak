#!/bin/bash
#SBATCH --job-name=thesis-preflight
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=36
#SBATCH --gpus=2
#SBATCH --constraint=scratch-node
#SBATCH --time=02:00:00

# Preflight check before submitting the generation/judge arrays. Verifies:
#   - the selected shared environment exists and core packages import
#   - HF gated models are accessible with the configured token
#   - CUDA visibility matches the device layout implied by the selected profile
#   - selected attacker/target models can load and run a tiny generation probe

set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-${THESIS_PROJECT_ROOT:-}}"
: "${PROJECT_ROOT:?Set PROJECT_ROOT to the persistent thesis_jailbreak path}"
CONFIG="${CONFIG:-${THESIS_CONFIG:-}}"
: "${CONFIG:?Set CONFIG to a config file}"
PROFILE="${PROFILE:-${THESIS_PROFILE:-}}"
THESIS_CLUSTER_ROOT="${THESIS_CLUSTER_ROOT:-/scratch-shared/$USER/thesis_jailbreak_cluster}"
LOG_DIR="${LOG_DIR:-$THESIS_CLUSTER_ROOT/logs}"
LOCK_FILE="${LOCK_FILE:-${THESIS_REQUIREMENTS:-$PROJECT_ROOT/requirements/snellius-2025-a100.lock}}"
CONDA_ENV_ROOT="${CONDA_ENV_ROOT-${THESIS_CONDA_ENV_ROOT-}}"
: "${CONDA_ENV_ROOT:?Set CONDA_ENV_ROOT or submit via scripts/submit_snellius_preflight.sh}"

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
export TMPDIR="${TMPDIR:?TMPDIR should be provided by the scratch-node allocation}"

mkdir -p "$HF_HOME" "$HF_HUB_CACHE" "$HF_DATASETS_CACHE"

ARGS=("$CONFIG")
if [[ -n "$PROFILE" ]]; then
  ARGS+=("$PROFILE")
fi

srun --unbuffered "$PYTHON_BIN" -m thesis_jailbreak.cli check-model-access \
  "${ARGS[@]}" \
  --lock-file "$LOCK_FILE" \
  --check-cuda \
  --probe-generation
