#!/bin/bash
#SBATCH --job-name=arm-compare
#SBATCH --partition=devel
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

# Paired cluster-bootstrap comparison of arms against the baseline. CPU-only: it reads
# the per-row blocks the eval jobs already wrote, so no GPU and no re-inference.
#
# BASE_ROB / BASE_FLIP / ARMS / OUT / NOTE are passed via --export=ALL.

set -euo pipefail
module reset
module load StdEnv/2020 python/3.9
REPO=/nfs/roberts/project/cpsc4710/cpsc4710_ch2499/genome-robustness
cd "$REPO"
export TMPDIR="$REPO/outputs/tmp" PYTHONNOUSERSITE=1
mkdir -p "$TMPDIR" logs results

.venv/bin/python scripts/compare_arms.py \
  --base_rob "$BASE_ROB" \
  --base_flip "${BASE_FLIP:-}" \
  --arms "$ARMS" \
  --out "$OUT" ${NOTE:+--note "$NOTE"}
