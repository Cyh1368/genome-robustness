#!/bin/bash
#SBATCH --job-name=m10b-m11
#SBATCH --partition=gpu_h100
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=/nfs/roberts/project/cpsc4710/cpsc4710_ch2499/genome-robustness/logs/m10b-m11-%j.out
#SBATCH --error=/nfs/roberts/project/cpsc4710/cpsc4710_ch2499/genome-robustness/logs/m10b-m11-%j.err

# M10b -- the position-restricted MULTI-edit probe, and M11 (UMAP) after its unpacking fix.
#
# Why a second probe: every single-nucleotide cell in M10a flips between 0.05% and 0.3% of
# the time, for both models, with every interval overlapping every other. That is not a
# null result about codon position, it is a measurement below the model's sensitivity
# threshold. M3 already showed SFR is 0.0058 at ~16 nt of edits and 0.0758 at ~97 nt, so a
# probe at 1 nt cannot see anything. M10b holds the edit count equal across every cell at
# 20 or 40 nucleotides, which is size-matched by construction rather than by correction.
#
# The single-edit probe is minimised here (--n-genes 1 --subs-per-cell 1) rather than
# removed, so the script still exercises the same code path; its real output already exists
# in results/codon_position_probe_*.json and is not overwritten because --out differs.

set -euo pipefail
ROOT=/nfs/roberts/project/cpsc4710/cpsc4710_ch2499/genome-robustness
cd "$ROOT"
source .venv/bin/activate
export HF_HOME="$ROOT/.cache/huggingface"
export TRANSFORMERS_CACHE="$HF_HOME"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MPLBACKEND=Agg
mkdir -p logs results figures
python -m pip install -q matplotlib umap-learn
bash scripts/patch_dnabert2_attention.sh

BASE="$ROOT/outputs/card_amr_binary_dnabert2"
CON="$ROOT/outputs/contrastive_lam1.0_p0.5_tau0.1"

python -c "
import hashlib,sys
h=hashlib.sha256(open('scripts/variants.py','rb').read()).hexdigest()
print('variants.py sha256',h)
want='${EXPECT_VARIANTS_SHA:-}'
if want and h!=want:
    print(f'ERROR: variants.py {h} != expected {want}', file=sys.stderr); sys.exit(1)
"

for N in 20 40; do
  for pair in "baseline:$BASE" "contrastive:$CON"; do
    LBL=${pair%%:*}; MODEL=${pair#*:}
    echo "=== multi-edit probe: n=$N edits, $LBL ==="
    python scripts/codon_position_probe.py --model-path "$MODEL" \
      --data-dir data/frozen/card_amr_binary_v1 --split test --skip-ig \
      --n-genes 1 --subs-per-cell 1 \
      --multi-edits "$N" --multi-genes 400 --multi-per-cell 3 \
      --out "results/codon_position_multi${N}_${LBL}.json"
  done
done

echo "=== M11: UMAP before/after ==="
python scripts/embedding_maps.py \
  --model baseline="$BASE" --model contrastive="$CON" \
  --data-dir data/frozen/card_amr_binary_v1 --split test \
  --n-genes 300 --p 0.3 \
  --fig figures/embedding_umap.png --out results/embedding_maps.json

echo "=== done ==="
