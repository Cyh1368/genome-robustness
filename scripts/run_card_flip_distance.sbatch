#!/bin/bash
# Milestone 4: minimum flip distance under synonymous-only edits.
#
#   sbatch --wait scripts/run_card_flip_distance.sbatch
#
# Reads the frozen split and verifies its checksums first. Defaults to the test
# split for reporting; set SPLIT=train when this is used for mining (M6) so a
# search never touches the held-out data.
#SBATCH --job-name=flipdist-card
#SBATCH --partition=gpu_h100
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=/nfs/roberts/project/cpsc4710/cpsc4710_ch2499/genome-robustness/logs/flipdist-card-%j.out
#SBATCH --error=/nfs/roberts/project/cpsc4710/cpsc4710_ch2499/genome-robustness/logs/flipdist-card-%j.err

set -euo pipefail
ROOT=/nfs/roberts/project/cpsc4710/cpsc4710_ch2499/genome-robustness
cd "$ROOT"
source .venv/bin/activate
export HF_HOME="$ROOT/.cache/huggingface"
export TRANSFORMERS_CACHE="$HF_HOME"
mkdir -p logs results

MODEL_PATH="${MODEL_PATH:-$ROOT/outputs/card_amr_binary_dnabert2}"
DATA_DIR="${DATA_DIR:-$ROOT/data/frozen/card_amr_binary_v1}"
SPLIT="${SPLIT:-test}"
TAG="${TAG:-dnabert2_card_test}"
BUDGET="${BUDGET:-12}"
CANDIDATES="${CANDIDATES:-16}"

test -s "$MODEL_PATH/config.json" || { echo "no model at $MODEL_PATH" >&2; exit 1; }

echo "--- verifying dataset checksums before spending GPU time ---"
python scripts/freeze_dataset.py verify --version card_amr_binary_v1 --data-dir "$DATA_DIR"

bash scripts/patch_dnabert2_attention.sh

echo "--- minimum flip distance on the $SPLIT split ---"
python scripts/flip_distance.py \
  --model-path "$MODEL_PATH" \
  --data-dir "$DATA_DIR" \
  --split "$SPLIT" \
  --budget "$BUDGET" \
  --candidates-per-step "$CANDIDATES" \
  --batch-size 64 \
  --bootstrap 2000 \
  --out "results/flip_distance_${TAG}.json"

echo "Flip-distance search complete ($(date -Is))"
