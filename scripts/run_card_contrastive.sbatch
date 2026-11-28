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
# Left empty for the M5 random-positives arm. The variable is HARD_POSITIVES, not HARD;
# passing HARD= silently trains a second random-positive arm instead.
HARD_POSITIVES="${HARD_POSITIVES:-}"
HARD_FLAG=()
# NAME_SUFFIX keeps seed replicates from colliding. It must be part of NAME, not a
# caller-supplied tag: the output directory is derived from NAME, and the first
# corrected chain learned that the hard way when two arms shared a directory.
NAME="contrastive_lam${LAMBDA_CON}_p${RECODING_P}_tau${TEMPERATURE}"
# Proposal ablation: NO_DESTRUCTIVE_NEGATIVES=1 drops the missense negative from the
# InfoNCE candidate set. It must reach NAME, or the ablated run silently overwrites the
# published arm -- the output directory is derived from NAME and nothing else.
NO_DESTRUCTIVE_NEGATIVES="${NO_DESTRUCTIVE_NEGATIVES:-0}"
# ContrastiveTrainingArguments defaults weight_decay to 0.01, while DNABERT_2/finetune/
# train.py leaves it at the transformers default of 0.0. Neither launch line mentions it,
# so the difference is invisible in a diff of the two scripts -- it lives in a dataclass
# default. Set it explicitly so a control that is meant to match M2's recipe actually
# does. Default preserves every published arm.
WEIGHT_DECAY="${WEIGHT_DECAY:-0.01}"
NAME="${NAME}${NAME_SUFFIX:-}"
# Same reasoning as above: an arm that differs only in weight decay must not land in the
# published arm's directory.
if [ "$WEIGHT_DECAY" != "0.01" ]; then
  NAME="${NAME}_wd${WEIGHT_DECAY}"
fi
if [ "$NO_DESTRUCTIVE_NEGATIVES" = "1" ]; then
  NAME="${NAME}_nodestructive"
fi
if [ -n "$HARD_POSITIVES" ]; then
  HARD_FLAG=(--hard_positives "$HARD_POSITIVES")
  NAME="${NAME}_hard"
  [ -f "$HARD_POSITIVES" ] || { echo "missing mined file: $HARD_POSITIVES"; exit 1; }
  # The mined positives were produced at one specific p. Training at a different p
  # would contrast a mined edit budget against a randomly-generated one of another
  # size, which is the kind of silent mismatch this project keeps getting bitten by.
  MINED_P=$(python -c "import json;print(json.load(open('${HARD_POSITIVES%.tsv}.stats.json'))['recoding_p'])")
# Output-directory collision guard. NAME is derived from the hyperparameters, so two
# arms that differ only in HARD_POSITIVES -- or a caller that sets the wrong variable
# name -- land in the same directory and interleave checkpoints. That happened on
# 2026-11-28: jobs 34956649 and 34956650 both trained random-positive arms into
# outputs/contrastive_lam1.0_p0.5_tau0.1 because the chain passed HARD= instead of
# HARD_POSITIVES=, and both reported success. Refuse to write into a finished model
# directory unless explicitly told to.
if [ -e "$ROOT/outputs/$NAME/pytorch_model.bin" ] || [ -e "$ROOT/outputs/$NAME/model.safetensors" ]; then
  if [ "${OVERWRITE:-0}" != "1" ]; then
    echo "ERROR: outputs/$NAME already holds a trained model. Refusing to overwrite it" >&2
    echo "       (set OVERWRITE=1 if this is deliberate). If two arms were meant to run" >&2
    echo "       concurrently they must not share a NAME." >&2
    exit 1
  fi
fi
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
  --weight_decay "$WEIGHT_DECAY" \
  --num_train_epochs 5 \
  --fp16 \
  --save_steps 200 --eval_steps 200 --evaluation_strategy steps \
  --warmup_steps 50 --logging_steps 25 --save_total_limit 2 \
  --seed "${SEED:-42}" \
  --use_destructive_negatives "$([ "$NO_DESTRUCTIVE_NEGATIVES" = "1" ] && echo False || echo True)" \
  --output_dir "$ROOT/outputs/$NAME" \
  --log_level info

echo "Contrastive training complete ($(date -Is))"
