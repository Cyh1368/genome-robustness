#!/bin/bash
#SBATCH --job-name=eval-nt-rob
#SBATCH --partition=gpu_h100
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --output=/nfs/roberts/project/cpsc4710/cpsc4710_ch2499/genome-robustness/logs/eval-nt-rob-%j.out
#SBATCH --error=/nfs/roberts/project/cpsc4710/cpsc4710_ch2499/genome-robustness/logs/eval-nt-rob-%j.err

# Re-evaluate the NT v2 robustness metrics WITHOUT retraining, using the corrected
# missense_recode. run_card_nt.sbatch trains and evaluates together, so a metric-only
# rerun needs its own script.
#
# Environment is copied verbatim from run_card_nt.sbatch: the venv's own torch, no
# modules at all. The first version of this script tried to load torch/2.4.1 and
# StdEnv/2020 and died in three seconds -- run_card_nt.sbatch loads no modules, so
# evaluating NT under a different torch build than trained it is not even available as
# an option here. Keep the two in sync.

set -euo pipefail
ROOT=/nfs/roberts/project/cpsc4710/cpsc4710_ch2499/genome-robustness
cd "$ROOT"
source .venv/bin/activate
export HF_HOME="$ROOT/.cache/huggingface"
export TRANSFORMERS_CACHE="$HF_HOME"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p logs results outputs

MODEL="${MODEL:-$ROOT/outputs/card_amr_binary_ntv2}"
TAG="${TAG:-ntv2_fixed_test}"
P_VALUES="${P_VALUES:-0.05 0.1 0.3}"
BOOTSTRAP="${BOOTSTRAP:-1000}"

# The corrected generator must be byte-identical to the one the DNABERT-2 arm is
# re-evaluated with, or "the fragility replicates" becomes a comparison of two
# different variant generators rather than two models.
python -c "
import hashlib,sys
h=hashlib.sha256(open('scripts/variants.py','rb').read()).hexdigest()
print('variants.py sha256',h)
want='${EXPECT_VARIANTS_SHA:-}'
if want and h!=want:
    print(f'ERROR: variants.py {h} != expected {want}; the two arms would not be '
          f'comparable', file=sys.stderr); sys.exit(1)
"

echo "=== NT robustness (corrected missense) ==="
# No srun here: run_card_nt.sbatch runs python directly inside its allocation, and
# srun --overlap on a job that set --mem= trips "SLURM_MEM_PER_CPU, SLURM_MEM_PER_GPU
# and SLURM_MEM_PER_NODE are mutually exclusive".
python scripts/eval_robustness.py \
    --model-path "$MODEL" \
    --data-dir data/frozen/card_amr_binary_v1 --split test \
    --p-values $P_VALUES --variants-per-seq 5 --seed 0 \
    --max-length 512 --batch-size 16 --bootstrap "$BOOTSTRAP" \
    --out "results/robustness_${TAG}.json"
echo "=== done ==="
