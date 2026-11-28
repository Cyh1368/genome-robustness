#!/bin/bash
# Milestone 1 verification: the dataset is well formed and the variant
# generators do what variants.py claims.
#
#   sbatch --wait scripts/verify_card_m1.sbatch
#
# Every robustness number in this project rests on the assumption that a
# synonymous recoding leaves the translated protein untouched while a
# frameshift or nonsense edit does not. This checks that on real CARD
# sequences before any model is run, and reports how many rows of each split
# are valid coding sequences (the only rows the edits are defined on).
#SBATCH --job-name=verify-card-m1
#SBATCH --partition=day
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/nfs/roberts/project/cpsc4710/cpsc4710_ch2499/genome-robustness/logs/verify-card-m1-%j.out
#SBATCH --error=/nfs/roberts/project/cpsc4710/cpsc4710_ch2499/genome-robustness/logs/verify-card-m1-%j.err

set -euo pipefail
ROOT=/nfs/roberts/project/cpsc4710/cpsc4710_ch2499/genome-robustness
cd "$ROOT"
source .venv/bin/activate
mkdir -p logs

DATA_DIR="${DATA_DIR:-$ROOT/data/frozen/card_amr_binary_v1}"

echo "dataset under test: $DATA_DIR"

echo "######## 1/3 reading-frame audit of raw CARD positives ########"
python scripts/audit_card_frames.py data/card_raw

echo
echo "######## 2/3 reading-frame audit of each built split ########"
python scripts/audit_frames.py "$DATA_DIR"

echo
echo "######## 3/3 variant-generator invariants on the test split ########"
python scripts/test_variants.py "$DATA_DIR/test.csv"

echo
echo "Milestone 1 verification complete ($(date -Is))"
