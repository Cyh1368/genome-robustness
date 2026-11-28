#!/bin/bash
# Milestone 2: fine-tune DNABERT-2-117M on the CARD AMR binary task.
#
# Requires bootstrap_env.sbatch and stage_card_dnabert2.sbatch to have finished.
#
#   sbatch --dependency=afterok:<stage_job_id> scripts/run_card_dnabert2.sbatch
#
# The reported run (job 32221728, 10 m 22 s, macro-F1 0.9565) used one A5000:
#   sbatch --partition=gpu --gres=gpu:a5000:1 scripts/run_card_dnabert2.sbatch
# The default below is gpu_h100, which usually starts sooner. Compare
# `sbatch --test-only` start estimates before submitting; gpu_h200 caps requests
# at 6 CPUs per GPU, so the -c 12 below would be rejected there.
#SBATCH --job-name=card-dnabert2
#SBATCH --partition=gpu_h100
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --output=/nfs/roberts/project/cpsc4710/cpsc4710_ch2499/genome-robustness/logs/card-dnabert2-%j.out
#SBATCH --error=/nfs/roberts/project/cpsc4710/cpsc4710_ch2499/genome-robustness/logs/card-dnabert2-%j.err

set -euo pipefail
ROOT=/nfs/roberts/project/cpsc4710/cpsc4710_ch2499/genome-robustness
cd "$ROOT"
source .venv/bin/activate
export HF_HOME="$ROOT/.cache/huggingface"
export TRANSFORMERS_CACHE="$HF_HOME"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$HF_HOME" outputs logs

# Always train and score on the frozen canonical split, never on a fresh draw:
# before the freeze, two runs of the builder shared only ~11% of their test
# sequences, which makes any cross-model comparison meaningless.
DATA_DIR="${DATA_DIR:-$ROOT/data/frozen/card_amr_binary_v1}"

python -c 'import torch, transformers, peft, Bio, sklearn, accelerate'
test -s "$DATA_DIR/train.csv" -a -s "$DATA_DIR/dev.csv" -a -s "$DATA_DIR/test.csv" \
  || { echo "missing frozen split at $DATA_DIR; run stage_card_dnabert2.sbatch then" \
             "scripts/freeze_dataset.py freeze --version card_amr_binary_v1" >&2; exit 1; }
test -d DNABERT_2/finetune

if [ -f "$ROOT/results/dataset_manifest_card_amr_binary_v1.json" ]; then
  echo "--- verifying dataset checksums before spending GPU time ---"
  python scripts/freeze_dataset.py verify --version card_amr_binary_v1 --data-dir "$DATA_DIR"
fi

# Bouchet's container Python has no Python.h, so DNABERT-2's optional Triton
# flash-attention JIT cannot build. Select the supported PyTorch attention
# fallback (weights, tokenizer and task are unchanged).
bash scripts/patch_dnabert2_attention.sh

# Seed replicates. The proposal specifies three seeds per configuration; everything
# published so far is a single seed (42, the train.py default, which this script used to
# hard-code by omission). SEED and NAME_SUFFIX let one script produce all of them.
# NAME_SUFFIX must be empty for seed 42 so the published artifacts keep their names.
SEED="${SEED:-42}"
NAME_SUFFIX="${NAME_SUFFIX:-}"
NAME="card_amr_binary_dnabert2${NAME_SUFFIX}"
echo "training baseline with seed=$SEED into outputs/$NAME"

cd DNABERT_2/finetune
python train.py \
  --model_name_or_path zhihan1996/DNABERT-2-117M \
  --data_path "$DATA_DIR" \
  --kmer -1 \
  --run_name "$NAME" \
  --model_max_length 512 \
  --per_device_train_batch_size 8 \
  --per_device_eval_batch_size 16 \
  --gradient_accumulation_steps 4 \
  --learning_rate 3e-5 \
  --num_train_epochs 5 \
  --fp16 \
  --save_steps 200 \
  --eval_steps 200 \
  --evaluation_strategy steps \
  --warmup_steps 50 \
  --logging_steps 25 \
  --save_total_limit 2 \
  --save_model True \
  --seed "$SEED" \
  --output_dir "$ROOT/outputs/$NAME" \
  --log_level info \
  --find_unused_parameters False

# Compare against the committed reference metrics from job 32221728.
python - "$ROOT" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
new = json.loads((root / "outputs/card_amr_binary_dnabert2/results"
                         / "card_amr_binary_dnabert2/eval_results.json").read_text())
ref_path = root / "results/card_amr_binary_dnabert2_eval.json"
print("\n=== test metrics (this run) ===")
for k, v in sorted(new.items()):
    print(f"  {k:<28} {v:.4f}" if isinstance(v, float) else f"  {k:<28} {v}")
if ref_path.exists():
    ref = json.loads(ref_path.read_text())
    print("\n=== vs committed reference (job 32221728) ===")
    worst = 0.0
    for k in sorted(set(new) & set(ref)):
        if not isinstance(new[k], (int, float)) or not isinstance(ref[k], (int, float)):
            continue
        d = abs(new[k] - ref[k])
        worst = max(worst, d)
        print(f"  {k:<28} {new[k]:.4f}  ref {ref[k]:.4f}  |diff| {d:.4f}")
    print(f"\nmax absolute difference: {worst:.4f}")
print("\nTraining complete.")
PY
