#!/bin/bash
#SBATCH --job-name=m10-m11-gpu
#SBATCH --partition=gpu_h100
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=/nfs/roberts/project/cpsc4710/cpsc4710_ch2499/genome-robustness/logs/m10-m11-gpu-%j.out
#SBATCH --error=/nfs/roberts/project/cpsc4710/cpsc4710_ch2499/genome-robustness/logs/m10-m11-gpu-%j.err

# M10 (codon-position sensitivity + integrated gradients) and M11 (UMAP before/after).
# Both are GPU-light and share one allocation so they queue behind the seed replicates
# rather than each taking a slot.
#
# Environment copied from eval_card_robustness.sbatch: venv only, no modules. The three
# scripts in this project that invented their own module setup each failed for a
# different reason -- `module reset` leaves StdEnv unaddressable, and srun --overlap
# conflicts with --mem= -- so the rule here is to copy the script that works.

set -euo pipefail
REPO=/nfs/roberts/project/cpsc4710/cpsc4710_ch2499/genome-robustness
cd "$REPO"
source .venv/bin/activate
export HF_HOME="$REPO/.cache/huggingface"
export TRANSFORMERS_CACHE="$HF_HOME"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MPLBACKEND=Agg
mkdir -p logs results figures

# matplotlib and umap-learn are not in requirements.txt because only this analysis uses
# them; installed here rather than bloating the training environment.
python -m pip install -q matplotlib umap-learn
bash scripts/patch_dnabert2_attention.sh

BASE="$REPO/outputs/card_amr_binary_dnabert2"
CON="$REPO/outputs/contrastive_lam1.0_p0.5_tau0.1"

# embedding_maps calls missense_recode, so pin the generator: an uncorrected control
# here would draw the "after" panel with stop-codon-bearing negatives and the picture
# would look like the intended geometry for the wrong reason.
python -c "
import hashlib,sys
h=hashlib.sha256(open('scripts/variants.py','rb').read()).hexdigest()
print('variants.py sha256',h)
want='${EXPECT_VARIANTS_SHA:-}'
if want and h!=want:
    print(f'ERROR: variants.py {h} != expected {want}', file=sys.stderr); sys.exit(1)
"

echo "=== M10a: positional substitution probe, baseline ==="
python scripts/codon_position_probe.py --model-path "$BASE" \
  --data-dir data/frozen/card_amr_binary_v1 --split test --skip-ig \
  --n-genes 500 --subs-per-cell 4 \
  --out results/codon_position_probe_baseline.json

echo "=== M10b: positional substitution probe, contrastive arm ==="
python scripts/codon_position_probe.py --model-path "$CON" \
  --data-dir data/frozen/card_amr_binary_v1 --split test --skip-ig \
  --n-genes 500 --subs-per-cell 4 \
  --out results/codon_position_probe_contrastive.json

echo "=== M10c: integrated gradients, baseline ==="
# Non-fatal. IG needs a backward pass through DNABERT-2's custom attention, which has
# already cost two jobs (first the inputs_embeds plumbing bug, then whatever this is); the
# substitution probe above and the UMAP below do not depend on it and must not be lost
# with it. Failure is recorded, not hidden: see results/codon_position_ig_*.status.
run_ig() {
  local label=$1 model=$2 out=$3
  if python scripts/codon_position_probe.py --model-path "$model" \
       --data-dir data/frozen/card_amr_binary_v1 --split test \
       --n-genes 60 --ig-genes 40 --ig-steps 16 --subs-per-cell 1 \
       --out "$out"; then
    echo ok > "${out%.json}.status"
  else
    echo FAILED > "${out%.json}.status"
    echo "WARNING: integrated gradients failed for $label; substitution probe unaffected" >&2
  fi
}
run_ig baseline "$BASE" results/codon_position_ig_baseline.json

echo "=== M10d: integrated gradients, contrastive arm ==="
run_ig contrastive "$CON" results/codon_position_ig_contrastive.json

echo "=== M11: UMAP before/after ==="
python scripts/embedding_maps.py \
  --model baseline="$BASE" --model contrastive="$CON" \
  --data-dir data/frozen/card_amr_binary_v1 --split test \
  --n-genes 300 --p 0.3 \
  --fig figures/embedding_umap.png --out results/embedding_maps.json

echo "=== done ==="
