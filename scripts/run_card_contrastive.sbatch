#!/bin/bash
# Milestone 5, stage 2: train the selected contrastive configuration and read the
# test split exactly once.
#
#   sbatch --wait scripts/run_card_contrastive.sbatch
#
# The configuration comes from results/contrastive_sweep_selection.json, which
# was chosen on dev loss only. Override for an ablation:
#   sbatch --export=ALL,LAMBDA_CON=2.0,RECODING_P=0.3 scripts/run_card_contrastive.sbatch
#
# This is the only M5 job that opens test.csv. Do not point it at a configuration
# that was not selected on dev: that would be tuning on the test split.
#SBATCH --job-name=con-final
#SBATCH --partition=gpu_h100
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=/nfs/roberts/project/cpsc4710/cpsc4710_ch2499/genome-robustness/logs/con-final-%j.out
#SBATCH --error=/nfs/roberts/project/cpsc4710/cpsc4710_ch2499/genome-robustness/logs/con-final-%j.err

set -euo pipefail
ROOT=/nfs/roberts/project/cpsc4710/cpsc4710_ch2499/genome-robustness
cd "$ROOT"
source .venv/bin/activate
export HF_HOME="$ROOT/.cache/huggingface"
export TRANSFORMERS_CACHE="$HF_HOME"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p logs results outputs

DATA_DIR="$ROOT/data/frozen/card_amr_binary_v1"
BASE=zhihan1996/DNABERT-2-117M
SEL="results/contrastive_sweep_selection.json"

# Take lambda/p from the dev-selected configuration unless overridden on submit.
if [ -f "$SEL" ]; then
  LAMBDA_CON="${LAMBDA_CON:-$(python -c "import json;print(json.load(open('$SEL'))['lambda_con'])")}"
  RECODING_P="${RECODING_P:-$(python -c "import json;print(json.load(open('$SEL'))['recoding_p'])")}"
  TEMPERATURE="${TEMPERATURE:-$(python -c "import json;print(json.load(open('$SEL'))['temperature'])")}"
else
  LAMBDA_CON="${LAMBDA_CON:-1.0}"; RECODING_P="${RECODING_P:-0.3}"; TEMPERATURE="${TEMPERATURE:-0.1}"
fi
# M6 arm: point at a mined hard-positive TSV to train the "hard positives" variant.
# Left empty for the M5 random-positives arm.
HARD_POSITIVES="${HARD_POSITIVES:-}"
HARD_FLAG=()
NAME="contrastive_lam${LAMBDA_CON}_p${RECODING_P}_tau${TEMPERATURE}"
if [ -n "$HARD_POSITIVES" ]; then
  HARD_FLAG=(--hard_positives "$HARD_POSITIVES")
  NAME="${NAME}_hard"
  [ -f "$HARD_POSITIVES" ] || { echo "missing mined file: $HARD_POSITIVES"; exit 1; }
  # The mined positives were produced at one specific p. Training at a different p
  # would contrast a mined edit budget against a randomly-generated one of another
  # size, which is the kind of silent mismatch this project keeps getting bitten by.
  MINED_P=$(python -c "import json;print(json.load(open('${HARD_POSITIVES%.tsv}.stats.json'))['recoding_p'])")
  if [ "$MINED_P" != "$RECODING_P" ]; then
    echo "refusing: mined at p=$MINED_P but training at p=$RECODING_P"; exit 1
  fi
fi
echo "selected configuration: lambda=$LAMBDA_CON p=$RECODING_P tau=$TEMPERATURE hard=${HARD_POSITIVES:-none}"

python scripts/freeze_dataset.py verify --version card_amr_binary_v1 --data-dir "$DATA_DIR"
bash scripts/patch_dnabert2_attention.sh

python scripts/train_contrastive.py \
  --model_name_or_path "$BASE" \
  --data_path "$DATA_DIR" \
  --run_name "$NAME" \
  "${HARD_FLAG[@]}" \
  --lambda_con "$LAMBDA_CON" --recoding_p "$RECODING_P" --temperature "$TEMPERATURE" \
  --model_max_length 512 \
  --per_device_train_batch_size 8 \
  --per_device_eval_batch_size 16 \
  --gradient_accumulation_steps 4 \
  --learning_rate 3e-5 \
  --num_train_epochs 5 \
  --fp16 \
  --save_steps 200 --eval_steps 200 --evaluation_strategy steps \
  --warmup_steps 50 --logging_steps 25 --save_total_limit 2 \
  --seed 42 \
  --output_dir "$ROOT/outputs/$NAME" \
  --log_level info

echo "Contrastive training complete ($(date -Is))"
