#!/bin/bash
# Milestone 5, stage 1: select the contrastive weight lambda and the recoding
# fraction p on the DEV split only.
#
#   sbatch --wait scripts/sweep_card_contrastive.sbatch
#
# Contamination protocol: every run here passes --no_test_eval, so test.csv is
# never opened by this job. Selection is on dev_loss. The chosen configuration is
# then run once by run_card_contrastive.sbatch, which is the only M5 job that
# reads the test split.
#
# lambda_con=0 is included as the matched control: it is the same code path with
# the contrastive term switched off, so any difference against it is attributable
# to the objective rather than to a different trainer.
#SBATCH --job-name=con-sweep
#SBATCH --partition=gpu_h100
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=/nfs/roberts/project/cpsc4710/cpsc4710_ch2499/genome-robustness/logs/con-sweep-%j.out
#SBATCH --error=/nfs/roberts/project/cpsc4710/cpsc4710_ch2499/genome-robustness/logs/con-sweep-%j.err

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

python scripts/freeze_dataset.py verify --version card_amr_binary_v1 --data-dir "$DATA_DIR"
bash scripts/patch_dnabert2_attention.sh

run_one () {          # $1=lambda  $2=p  $3=tau
  local lam="$1" p="$2" tau="$3"
  local name="sweep_lam${lam}_p${p}_tau${tau}"
  echo
  echo "######## $name  (dev only, test never opened) ########"
  python scripts/train_contrastive.py \
    --model_name_or_path "$BASE" \
    --data_path "$DATA_DIR" \
    --run_name "$name" \
    --lambda_con "$lam" --recoding_p "$p" --temperature "$tau" \
    --no_test_eval \
    --model_max_length 512 \
    --per_device_train_batch_size 8 \
    --per_device_eval_batch_size 16 \
    --gradient_accumulation_steps 4 \
    --learning_rate 3e-5 \
    --num_train_epochs 5 \
    --fp16 \
    --save_steps 200 --eval_steps 200 --evaluation_strategy steps \
    --warmup_steps 50 --logging_steps 25 --save_total_limit 1 \
    --seed 42 \
    --output_dir "$ROOT/outputs/$name" \
    --log_level info
}

# lambda sweep at p=0.3
for lam in 0.0 0.5 1.0 2.0; do run_one "$lam" 0.3 0.1; done
# p sweep at the two most likely lambdas, to see whether the effect is p-specific
for p in 0.1 0.5; do run_one 1.0 "$p" 0.1; done

echo
echo "=== dev-loss ranking (selection signal; test was never read) ==="
python - <<'PY'
import json
from pathlib import Path
rows = []
for f in sorted(Path("results").glob("sweep_lam*.json")) + sorted(
        Path("outputs").glob("sweep_*/results/sweep_*.json")):
    d = json.loads(f.read_text())
    dev = d.get("dev", {})
    rows.append((dev.get("dev_loss", float("inf")), d["run_name"],
                 d["lambda_con"], d["recoding_p"],
                 dev.get("dev_f1"), d["collapse_guard"]["emb_std"],
                 d["collapse_guard"]["mean_cos"]))
rows.sort()
print(f"{'run':<28}{'lam':>6}{'p':>6}{'dev_loss':>10}{'dev_f1':>9}"
      f"{'emb_std':>10}{'mean_cos':>10}")
for loss, name, lam, p, f1, es, mc in rows:
    print(f"{name:<28}{lam:>6}{p:>6}{loss:>10.5f}"
          f"{(f1 if f1 is not None else float('nan')):>9.4f}{es:>10.4f}{mc:>10.4f}")
if rows:
    print(f"\nselected by dev_loss: {rows[0][1]}  (lambda={rows[0][2]}, p={rows[0][3]})")
    (root := Path("results")).mkdir(exist_ok=True)
    (root / "contrastive_sweep_selection.json").write_text(json.dumps(
        {"selected": rows[0][1], "lambda_con": rows[0][2], "recoding_p": rows[0][3],
         "temperature": 0.1, "selection_metric": "dev_loss",
         "ranking": [{"run": n, "lambda_con": l, "recoding_p": pp, "dev_loss": lo,
                      "dev_f1": f1, "emb_std": es, "mean_cos": mc}
                     for lo, n, l, pp, f1, es, mc in rows]}, indent=2) + "\n")
    print("wrote results/contrastive_sweep_selection.json")
PY

echo "Sweep complete ($(date -Is))"
