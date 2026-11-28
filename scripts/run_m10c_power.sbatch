#!/bin/bash
#SBATCH --job-name=m10c-power
#SBATCH --partition=gpu_h100
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/nfs/roberts/project/cpsc4710/cpsc4710_ch2499/genome-robustness/logs/m10c-power-%j.out
#SBATCH --error=/nfs/roberts/project/cpsc4710/cpsc4710_ch2499/genome-robustness/logs/m10c-power-%j.err

# M10c -- the multi-edit positional probe at the sample size needed to say something.
#
# M10b ran 288 variants per cell and returned flip rates of 0.007-0.031 with 1.96*se of
# 0.010-0.020: the intervals are as wide as the differences, so M10b cannot distinguish a
# codon-position effect from none. It also accepted --multi-per-cell and ignored it, so the
# intended replication never happened. This run uses every valid CDS in the split and four
# independent recodings per (gene, cell).
#
# The structural finding is expected to survive regardless, and is the more interesting one:
# pos1_syn is feasible for only ~72% of genes at 20 edits and ~4% at 40, because the genetic
# code offers ~28 position-1 synonymous options per gene against ~600 at position 3. The
# proposal's comparison is therefore unavailable at exactly the edit scale where the model is
# sensitive, which is a fact about the question rather than about the model.

set -euo pipefail
ROOT=/nfs/roberts/project/cpsc4710/cpsc4710_ch2499/genome-robustness
cd "$ROOT"
source .venv/bin/activate
export HF_HOME="$ROOT/.cache/huggingface"
export TRANSFORMERS_CACHE="$HF_HOME"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p logs results
bash scripts/patch_dnabert2_attention.sh

BASE="$ROOT/outputs/card_amr_binary_dnabert2"
CON="$ROOT/outputs/contrastive_lam1.0_p0.5_tau0.1"

for N in 20 40; do
  for pair in "baseline:$BASE" "contrastive:$CON"; do
    LBL=${pair%%:*}; MODEL=${pair#*:}
    echo "=== M10c: n=$N edits, $LBL ==="
    python scripts/codon_position_probe.py --model-path "$MODEL" \
      --data-dir data/frozen/card_amr_binary_v1 --split test --skip-ig \
      --n-genes 1 --subs-per-cell 1 \
      --multi-edits "$N" --multi-genes 1900 --multi-per-cell 4 \
      --out "results/codon_position_multi${N}b_${LBL}.json"
  done
done
echo "=== done ==="
