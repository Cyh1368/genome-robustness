#!/bin/bash
# Attack transfer: find synonymous recodings that flip one model, then test them on the others.
# Submit from the root of your own clone of the repository:
#     sbatch scripts/run_attack_transfer.sbatch
# Reads the trained models and frozen data from the shared project directory (read-only)
# and writes results/transfer_from_*.json in the directory you submit from.
#SBATCH --job-name=transfer
#SBATCH --account=cpsc4710
#SBATCH --partition=education_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=transfer_%j.out

set -euo pipefail
R=/nfs/roberts/project/cpsc4710/cpsc4710_ch2499/genome-robustness
cd "$SLURM_SUBMIT_DIR"

# A private copy of the Hugging Face cache, because the shared one is read-only for other
# accounts and DNABERT-2's custom model code is loaded from it.
export HF_HOME="$PWD/hf_cache"
if [ ! -d "$HF_HOME" ]; then
  echo "--- copying the Hugging Face cache (one time) ---"
  cp -a "$R/.cache/huggingface" "$HF_HOME"
fi
export TRANSFORMERS_CACHE="$HF_HOME"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
unset PYTHONPATH
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
bash scripts/patch_dnabert2_attention.sh

PY="$R/.venv/bin/python"
OUT="$R/outputs"
DATA="$R/data/frozen/card_amr_binary_v1"
BASELINE="$OUT/card_amr_binary_dnabert2"
CONTRASTIVE="$OUT/contrastive_lam1.0_p0.5_tau0.1"
NTV2="$OUT/card_amr_binary_ntv2"
mkdir -p results
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

echo "=== source: baseline ==="
"$PY" scripts/attack_transfer.py \
    --source baseline="$BASELINE" \
    --target contrastive="$CONTRASTIVE" --target ntv2="$NTV2" \
    --data-dir "$DATA" --batch-size 32 \
    --out results/transfer_from_baseline.json \
    --save-sequences results/transfer_from_baseline_sequences.csv

echo "=== source: contrastive ==="
"$PY" scripts/attack_transfer.py \
    --source contrastive="$CONTRASTIVE" \
    --target baseline="$BASELINE" --target ntv2="$NTV2" \
    --data-dir "$DATA" --batch-size 32 \
    --out results/transfer_from_contrastive.json \
    --save-sequences results/transfer_from_contrastive_sequences.csv

echo "=== done ==="
