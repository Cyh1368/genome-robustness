#!/bin/bash
# Build the Python environment for milestones M1 and M2.
#
# Run this as a CPU batch job, not on a login node and not inside the small
# interactive agent allocation: it downloads ~2.4 GB of wheels and writes a
# ~7 GB virtualenv to the project filesystem.
#
#   sbatch --wait scripts/bootstrap_env.sbatch
#
# Idempotent: re-running it reuses the existing venv and skips completed steps.
#SBATCH --job-name=bootstrap-env
#SBATCH --partition=day
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/nfs/roberts/project/cpsc4710/cpsc4710_ch2499/genome-robustness/logs/bootstrap-env-%j.out
#SBATCH --error=/nfs/roberts/project/cpsc4710/cpsc4710_ch2499/genome-robustness/logs/bootstrap-env-%j.err

set -euo pipefail
ROOT=/nfs/roberts/project/cpsc4710/cpsc4710_ch2499/genome-robustness
cd "$ROOT"
mkdir -p logs data/card_raw data/card_amr_binary outputs
export HF_HOME="$ROOT/.cache/huggingface"
mkdir -p "$HF_HOME"
export HF_HUB_ENABLE_HF_TRANSFER=0

VENV="$ROOT/.venv"

echo "=== [1/5] create virtualenv ($(date -Is)) ==="
if [ ! -x "$VENV/bin/python" ]; then
  python3 -m venv "$VENV"
fi
PY="$VENV/bin/python"
# setuptools must stay below 81: setuptools >= 81 no longer ships pkg_resources,
# and accelerate 0.20.3 imports it (accelerate/utils/torch_xla.py). Letting pip
# pull the newest setuptools makes `import accelerate` fail with
# ModuleNotFoundError: No module named 'pkg_resources'.
"$PY" -m pip install --upgrade pip "setuptools<81" wheel
"$PY" -c 'import pkg_resources; print("setuptools", __import__("setuptools").__version__, "pkg_resources OK")'
"$PY" -V

echo "=== [2/5] torch 2.5.1 + CUDA 12.4 runtime ($(date -Is)) ==="
if ! "$PY" -c 'import torch' 2>/dev/null; then
  "$PY" -m pip install --no-cache-dir torch==2.5.1 \
    --index-url https://download.pytorch.org/whl/cu124
fi
"$PY" -c 'import torch; print("torch", torch.__version__, "cuda-built:", torch.version.cuda)'

echo "=== [3/5] pinned training dependencies ($(date -Is)) ==="
if ! "$PY" -c 'import transformers, peft, Bio, sklearn, accelerate, evaluate, omegaconf, einops' 2>/dev/null; then
  "$PY" -m pip install --no-cache-dir -r requirements.txt
fi
"$PY" - <<'PY'
import numpy, sklearn, scipy, transformers, tokenizers, peft, accelerate, evaluate, Bio, einops, omegaconf, torch
print("numpy      ", numpy.__version__)
print("scipy      ", scipy.__version__)
print("transformers", transformers.__version__)
print("tokenizers ", tokenizers.__version__)
print("peft       ", peft.__version__)
print("accelerate ", accelerate.__version__)
print("evaluate   ", evaluate.__version__)
print("sklearn    ", sklearn.__version__)
print("biopython  ", Bio.__version__)
print("torch      ", torch.__version__)
assert numpy.__version__.startswith("1.24"), "numpy must stay on 1.x for scikit-learn 1.2.2"
PY

echo "=== [4/5] prefetch DNABERT-2-117M weights + remote code ($(date -Is)) ==="
"$PY" - <<'PY'
import os
from transformers import AutoTokenizer, AutoModelForSequenceClassification
name = "zhihan1996/DNABERT-2-117M"
tok = AutoTokenizer.from_pretrained(name, trust_remote_code=True, use_fast=True)
AutoModelForSequenceClassification.from_pretrained(name, trust_remote_code=True, num_labels=2)
print("prefetched", name, "->", os.environ.get("HF_HOME"))
PY

echo "=== [5/5] select the PyTorch attention fallback ($(date -Is)) ==="
bash "$ROOT/scripts/patch_dnabert2_attention.sh"

echo "=== environment summary ==="
du -sh "$VENV" "$HF_HOME" 2>/dev/null
"$PY" -c 'import torch; print("cuda available in batch (expected False):", torch.cuda.is_available())'
echo "Bootstrap complete ($(date -Is))"
