#!/bin/bash
# Milestone 6, stage 1: mine hard synonymous positives from the TRAIN split.
#
#   sbatch --wait scripts/mine_card_hard_positives.sbatch
#
# Reads only train.csv. mine_hard_positives.py rejects the test split outright.
# The mined file feeds scripts/run_card_contrastive.sbatch with HARD_POSITIVES=...,
# which is the "contrastive fine-tuning with hard-mined positives" arm of the
# proposal's four-way comparison.
#SBATCH --job-name=mine-hard
#SBATCH --partition=gpu_h100
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/nfs/roberts/project/cpsc4710/cpsc4710_ch2499/genome-robustness/logs/mine-hard-%j.out
#SBATCH --error=/nfs/roberts/project/cpsc4710/cpsc4710_ch2499/genome-robustness/logs/mine-hard-%j.err

set -euo pipefail
ROOT=/nfs/roberts/project/cpsc4710/cpsc4710_ch2499/genome-robustness
cd "$ROOT"
source .venv/bin/activate
export HF_HOME="$ROOT/.cache/huggingface"
export TRANSFORMERS_CACHE="$HF_HOME"
mkdir -p logs data/mined

DATA_DIR="$ROOT/data/frozen/card_amr_binary_v1"
# The miner scores candidates under the model that will be retrained, so it uses
# the M2 baseline. Mining from the contrastive model instead would be a second
# stage and is not what the proposal specifies.
MODEL="$ROOT/outputs/card_amr_binary_dnabert2"

python scripts/freeze_dataset.py verify --version card_amr_binary_v1 --data-dir "$DATA_DIR"
bash scripts/patch_dnabert2_attention.sh

# p must match the training run that consumes this file, or the mined positives
# are a different edit budget from the negatives they are contrasted against.
P="${RECODING_P:-0.3}"
python scripts/mine_hard_positives.py \
  --model_path "$MODEL" \
  --data_dir "$DATA_DIR" --split train \
  --recoding_p "$P" --candidates "${CANDIDATES:-32}" --seed 0 \
  --output "$ROOT/data/mined/train_hard_p${P}.tsv"

echo "Mining complete ($(date -Is))"
