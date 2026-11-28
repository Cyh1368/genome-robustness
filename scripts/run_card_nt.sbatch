#!/bin/bash
# Milestone 7: Nucleotide Transformer v2 as a second backbone, so that "genome
# language models are fragile" is not a claim about one architecture.
#
#   sbatch --wait scripts/run_card_nt.sbatch
#
# Baseline only: --lambda_con 0.0 gives the plain cross-entropy objective, the
# same thing M2 trained for DNABERT-2. Contrastive variants for this backbone are
# deliberately not run here -- the user scoped the project to the binary CARD task
# first, and M7 exists to show the M3/M4 findings are not DNABERT-2-specific.
#
# Contamination: every artifact this job writes is prefixed nt_ and the model goes
# to its own output directory. It never reads or overwrites a DNABERT-2 result.
#SBATCH --job-name=card-nt
#SBATCH --partition=gpu_h100
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=/nfs/roberts/project/cpsc4710/cpsc4710_ch2499/genome-robustness/logs/card-nt-%j.out
#SBATCH --error=/nfs/roberts/project/cpsc4710/cpsc4710_ch2499/genome-robustness/logs/card-nt-%j.err

set -euo pipefail
ROOT=/nfs/roberts/project/cpsc4710/cpsc4710_ch2499/genome-robustness
cd "$ROOT"
source .venv/bin/activate
export HF_HOME="$ROOT/.cache/huggingface"
export TRANSFORMERS_CACHE="$HF_HOME"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p logs results outputs

DATA_DIR="$ROOT/data/frozen/card_amr_binary_v1"
NT="InstaDeepAI/nucleotide-transformer-v2-100m-multi-species"
OUT="$ROOT/outputs/card_amr_binary_ntv2"

python scripts/freeze_dataset.py verify --version card_amr_binary_v1 --data-dir "$DATA_DIR"

# model_max_length 512, NOT the 2048 a "one token per nucleotide" backbone would
# need. stage_nt_v2.sbatch measured the actual ratio: EsmTokenizer here is a k-mer
# tokenizer (813 nt -> 139 tokens, ratio 0.171 ~ 1/5.85), and the longest test
# sequence, 2496 nt, is ~427 tokens. So 512 truncates nothing. Confirm before
# changing: results/NT_V2_TOKENIZER_FACTS.txt
python scripts/train_contrastive.py \
  --model_name_or_path "$NT" \
  --data_path "$DATA_DIR" \
  --run_name card_amr_binary_ntv2 \
  --lambda_con 0.0 \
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
  --output_dir "$OUT" \
  --log_level info

echo
echo "=== NT baseline robustness (same harness, same frozen test split) ==="
python scripts/eval_robustness.py \
  --model-path "$OUT" \
  --data-dir "$DATA_DIR" --split test \
  --p-values 0.05 0.1 0.3 --variants-per-seq 5 --seed 0 \
  --max-length 512 --batch-size 16 --bootstrap 2000 \
  --out "$ROOT/results/robustness_ntv2_card_test.json"

echo "NT baseline complete ($(date -Is))"
