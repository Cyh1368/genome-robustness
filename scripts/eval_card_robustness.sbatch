#!/bin/bash
# Milestone 3: measure baseline fragility of a fine-tuned model on the frozen
# CARD test split (SFR, size-matched control flip rate, DFR, embedding shift
# rate, macro-F1, with ARO-clustered bootstrap CIs).
#
#   sbatch --wait scripts/eval_card_robustness.sbatch
#
# Reads the frozen split and verifies its checksums before spending GPU time.
# Override MODEL_PATH / TAG to evaluate a different checkpoint:
#   sbatch --export=ALL,MODEL_PATH=outputs/foo,TAG=foo scripts/eval_card_robustness.sbatch
#SBATCH --job-name=eval-card-rob
#SBATCH --partition=gpu_h100
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=/nfs/roberts/project/cpsc4710/cpsc4710_ch2499/genome-robustness/logs/eval-card-rob-%j.out
#SBATCH --error=/nfs/roberts/project/cpsc4710/cpsc4710_ch2499/genome-robustness/logs/eval-card-rob-%j.err

set -euo pipefail
ROOT=/nfs/roberts/project/cpsc4710/cpsc4710_ch2499/genome-robustness
cd "$ROOT"
source .venv/bin/activate
export HF_HOME="$ROOT/.cache/huggingface"
export TRANSFORMERS_CACHE="$HF_HOME"
mkdir -p logs results

MODEL_PATH="${MODEL_PATH:-$ROOT/outputs/card_amr_binary_dnabert2}"
DATA_DIR="${DATA_DIR:-$ROOT/data/frozen/card_amr_binary_v1}"
TAG="${TAG:-dnabert2_card_test}"
VARIANTS="${VARIANTS:-5}"
P_VALUES="${P_VALUES:-0.05 0.10 0.30}"

test -s "$MODEL_PATH/config.json" || { echo "no model at $MODEL_PATH" >&2; exit 1; }
test -s "$DATA_DIR/test.meta.csv" || {
  echo "missing $DATA_DIR/test.meta.csv; run scripts/build_split_metadata.py first" >&2; exit 1; }

echo "--- verifying dataset checksums ---"
python scripts/freeze_dataset.py verify --version card_amr_binary_v1 --data-dir "$DATA_DIR"

# Same reason as in run_card_dnabert2.sbatch: no Python.h, so the Triton
# flash-attention JIT cannot build.
bash scripts/patch_dnabert2_attention.sh

echo "--- evaluating $MODEL_PATH ---"
# shellcheck disable=SC2086
python scripts/eval_robustness.py \
  --model-path "$MODEL_PATH" \
  --data-dir "$DATA_DIR" \
  --split test \
  --p-values $P_VALUES \
  --variants-per-seq "$VARIANTS" \
  --batch-size 32 \
  --bootstrap 2000 \
  --out "results/robustness_${TAG}.json"

echo "Evaluation complete ($(date -Is))"
