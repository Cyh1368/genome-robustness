#!/bin/bash
# Regression test for the dataset builder's determinism.
#
# This exists because it used to fail. prepare_card_dataset.py built the control
# pool with list(set(controls)); Python's default hash randomization makes set
# order vary per process, so two runs of the same script on the same input
# produced identically sized test splits sharing only ~11% of their sequences.
# The builder now sorts. This job proves that, and fails if it ever regresses.
#
#   sbatch --wait scripts/verify_dataset_determinism.sbatch
#SBATCH --job-name=det-card-data
#SBATCH --partition=day
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=/nfs/roberts/project/cpsc4710/cpsc4710_ch2499/genome-robustness/logs/det-card-data-%j.out
#SBATCH --error=/nfs/roberts/project/cpsc4710/cpsc4710_ch2499/genome-robustness/logs/det-card-data-%j.err

set -euo pipefail
ROOT=/nfs/roberts/project/cpsc4710/cpsc4710_ch2499/genome-robustness
cd "$ROOT"
source .venv/bin/activate

A=$(mktemp -d); B=$(mktemp -d); trap 'rm -rf "$A" "$B"' EXIT

echo "=== building the same split twice under different hash seeds ==="
PYTHONHASHSEED=1 python scripts/prepare_card_dataset.py --raw-dir data/card_raw --output-dir "$A"
PYTHONHASHSEED=7 python scripts/prepare_card_dataset.py --raw-dir data/card_raw --output-dir "$B"

echo
echo "=== checksums ==="
for split in train dev test; do
  h1=$(sha256sum "$A/$split.csv" | cut -d' ' -f1)
  h2=$(sha256sum "$B/$split.csv" | cut -d' ' -f1)
  if [ "$h1" = "$h2" ]; then echo "  $split  IDENTICAL  ${h1:0:16}…"; else echo "  $split  DIFFERS"; fi
done

python - "$A" "$B" <<'PY'
import sys
a, b = sys.argv[1], sys.argv[2]
bad = 0
for split in ("train", "dev", "test"):
    ra = [r.strip() for r in open(f"{a}/{split}.csv")][1:]
    rb = [r.strip() for r in open(f"{b}/{split}.csv")][1:]
    # Compare as multisets of (sequence, label) rows. A split can legitimately
    # contain the same sequence twice, so compare unique rows against unique
    # rows, not against the row count.
    sa = {r.split(",")[0] for r in ra}
    sb = {r.split(",")[0] for r in rb}
    overlap = len(sa & sb) / max(1, len(sa))
    identical_rows = ra == rb
    print(f"  {split}: {len(sa)} unique sequences, {len(sa & sb)} shared "
          f"({overlap:.1%}), row order identical: {identical_rows}")
    if not identical_rows or overlap < 0.999:
        bad += 1
if bad:
    sys.exit(f"FAIL: {bad} split(s) are not reproducible across PYTHONHASHSEED")
print("\nDeterminism PASS: PYTHONHASHSEED no longer changes the split.")
PY

echo
echo "=== --reuse round-trip ==="
C=$(mktemp -d); trap 'rm -rf "$A" "$B" "$C"' EXIT
python scripts/prepare_card_dataset.py --raw-dir data/card_raw --output-dir "$C" --reuse "$A"
for split in train dev test; do
  cmp -s "$A/$split.csv" "$C/$split.csv" && echo "  $split  reused byte-identical" || { echo "  $split  MISMATCH"; exit 1; }
done

echo
echo "Determinism verification complete ($(date -Is))"
