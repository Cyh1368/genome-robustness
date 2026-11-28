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
# BASE_ROB / BASE_FLIP / ARMS / ARMS_FLIP / OUT are passed via --export=ALL.
# ARMS and ARMS_FLIP are space-separated name=path lists, matched up by name.

set -euo pipefail
# No modules. This job needs only the venv's python plus numpy, and the module dance
# cost three failed submissions: after `module reset`, `module load StdEnv/2020` fails
# (reset restores it without an addressable version) and `module load python/3.9` then
# fails too. run_card_nt.sbatch already runs this way -- venv only, no modules -- so
# copy that rather than inventing a third pattern.
REPO=/nfs/roberts/project/cpsc4710/cpsc4710_ch2499/genome-robustness
cd "$REPO"
source .venv/bin/activate
export TMPDIR="$REPO/outputs/tmp" PYTHONNOUSERSITE=1
mkdir -p "$TMPDIR" logs results

# --arm is repeatable, so the space-separated list has to be word-split into
# separate flags. Quoting "$ARMS" would pass one malformed spec and die on split("=").
ARM_ARGS=()
for spec in $ARMS; do ARM_ARGS+=(--arm "$spec"); done
FLIP_ARGS=()
if [ -n "${BASE_FLIP:-}" ]; then FLIP_ARGS+=(--baseline_flip "$BASE_FLIP"); fi
for spec in ${ARMS_FLIP:-}; do FLIP_ARGS+=(--arm_flip "$spec"); done

.venv/bin/python scripts/compare_arms.py \
  --baseline "$BASE_ROB" \
  "${ARM_ARGS[@]}" \
  ${FLIP_ARGS[@]+"${FLIP_ARGS[@]}"} \
  --out "$OUT"
