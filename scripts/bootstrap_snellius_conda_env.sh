#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
THESIS_CLUSTER_ROOT="${THESIS_CLUSTER_ROOT:-/scratch-shared/$USER/thesis_jailbreak_cluster}"
LOCK_FILE="${LOCK_FILE:-${THESIS_REQUIREMENTS:-$PROJECT_ROOT/requirements/snellius-2025-a100.lock}}"
CONDA_ENV_ROOT="${CONDA_ENV_ROOT-${THESIS_CONDA_ENV_ROOT-$THESIS_CLUSTER_ROOT/conda/a100-default}}"

module purge
module load 2025
module load Anaconda3/2025.06-1
module load CUDA/12.9.1

source "$(conda info --base)/etc/profile.d/conda.sh"
LOCK_HASH="$(python3 -c "from hashlib import sha256; from pathlib import Path; print(sha256(Path(r\"$LOCK_FILE\").read_bytes()).hexdigest()[:12])")"

mkdir -p "$THESIS_CLUSTER_ROOT/conda" "$THESIS_CLUSTER_ROOT/cache" "$THESIS_CLUSTER_ROOT/logs"

if [[ ! -d "$CONDA_ENV_ROOT" ]]; then
  conda create -y -p "$CONDA_ENV_ROOT" python=3.12
fi

conda activate "$CONDA_ENV_ROOT"
printf '%s\n' "$LOCK_HASH" > "$CONDA_ENV_ROOT/.thesis_lock_hash"
python -m pip install --no-cache-dir --upgrade pip setuptools wheel
python -m pip install --no-cache-dir --requirement "$LOCK_FILE"
python -m pip install --no-cache-dir --no-deps --upgrade "$PROJECT_ROOT"

echo "Running import check..."
python - <<'PY'
import importlib
import sys

required = [
    "torch",
    "transformers",
    "datasets",
    "pyrit",
    "thesis_jailbreak",
    "bitsandbytes",
    "sentencepiece",
    "tiktoken",
]

failed = []
for name in required:
    try:
        importlib.import_module(name)
        print(f"  ok  {name}")
    except Exception as error:
        print(f"  FAIL  {name}: {error}")
        failed.append(name)

import torch
print(f"  cuda available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    for idx in range(torch.cuda.device_count()):
        print(f"    [{idx}] {torch.cuda.get_device_name(idx)}")

if failed:
    sys.exit(f"required imports failed: {failed}")
PY

echo "Shared Snellius conda environment ready at $CONDA_ENV_ROOT"
echo "Activate with: module purge && module load 2025 && module load Anaconda3/2025.06-1 && module load CUDA/12.9.1 && source \"\$(conda info --base)/etc/profile.d/conda.sh\" && conda activate \"$CONDA_ENV_ROOT\""
