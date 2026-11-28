#!/bin/bash
#SBATCH --job-name=m12-case-study
#SBATCH --partition=gpu_h100
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --output=/nfs/roberts/project/cpsc4710/cpsc4710_ch2499/genome-robustness/logs/m12-case-study-%j.out
#SBATCH --error=/nfs/roberts/project/cpsc4710/cpsc4710_ch2499/genome-robustness/logs/m12-case-study-%j.err

# M12 -- characterise the single synonymous edits that flip the baseline, and which of
# those genes the contrastive arm rescues.
#
# The baseline flip JSON predates the missense_recode correction and is used as-is on the
# grounds established in INVALIDATION_missense_recode.md: the flip search explores only
# synonymous edits and never calls missense_recode, so the bug cannot reach it.

set -euo pipefail
ROOT=/nfs/roberts/project/cpsc4710/cpsc4710_ch2499/genome-robustness
cd "$ROOT"
source .venv/bin/activate
export HF_HOME="$ROOT/.cache/huggingface"
export TRANSFORMERS_CACHE="$HF_HOME"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p logs results

bash scripts/patch_dnabert2_attention.sh

python scripts/case_study_single_edit.py \
  --model baseline="$ROOT/outputs/card_amr_binary_dnabert2" \
  --model contrastive="$ROOT/outputs/contrastive_lam1.0_p0.5_tau0.1" \
  --flip-json baseline="$ROOT/results/flip_distance_dnabert2_card_test.json" \
  --flip-json contrastive="$ROOT/results/flip_distance_contrastive_fixed.json" \
  --data-dir "$ROOT/data/frozen/card_amr_binary_v1" --split test \
  --max-genes 120 --out results/case_study_single_edit.json

echo "=== done ==="
