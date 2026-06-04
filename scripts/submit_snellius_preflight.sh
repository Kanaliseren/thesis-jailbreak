#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG="${1:-$PROJECT_ROOT/configs/snellius_main.yaml}"
PROFILE="${2:-main}"
THESIS_CLUSTER_ROOT="${THESIS_CLUSTER_ROOT:-/scratch-shared/$USER/thesis_jailbreak_cluster}"
LOG_DIR="${LOG_DIR:-$THESIS_CLUSTER_ROOT/logs}"
LOCK_FILE="${LOCK_FILE:-${THESIS_REQUIREMENTS:-$PROJECT_ROOT/requirements/snellius-2025-a100.lock}}"
CONDA_ENV_ROOT="${CONDA_ENV_ROOT-${THESIS_CONDA_ENV_ROOT-$THESIS_CLUSTER_ROOT/conda/a100-default}}"

mkdir -p "$LOG_DIR"
CONFIG_ABS="$(python3 -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).expanduser().resolve())' "$CONFIG")"
LOCK_FILE_ABS="$(python3 -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).expanduser().resolve())' "$LOCK_FILE")"

sbatch \
  --output="$LOG_DIR/preflight_%j.out" \
  --error="$LOG_DIR/preflight_%j.err" \
  --export="ALL,PROJECT_ROOT=$PROJECT_ROOT,CONFIG=$CONFIG_ABS,PROFILE=$PROFILE,THESIS_CLUSTER_ROOT=$THESIS_CLUSTER_ROOT,LOCK_FILE=$LOCK_FILE_ABS,CONDA_ENV_ROOT=$CONDA_ENV_ROOT,LOG_DIR=$LOG_DIR" \
  "$PROJECT_ROOT/slurm/preflight.sbatch"
