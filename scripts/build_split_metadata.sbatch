#!/bin/bash
# Build the (split).meta.csv sidecars for a frozen split: row index -> ARO term
# (positives) or source genome (controls), length, and valid-CDS flag.
#
# Needed by eval_robustness.py for ARO-clustered bootstrap CIs, and later by the
# codon-bias / organism-of-origin probe. Metadata is a sidecar, never extra
# columns on the split CSVs: DNABERT_2's train.py reads a 3-column CSV as
# sequence-pair classification.
#
#   sbatch --wait scripts/build_split_metadata.sbatch
#SBATCH --job-name=meta-card
#SBATCH --partition=day
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:45:00
#SBATCH --output=/nfs/roberts/project/cpsc4710/cpsc4710_ch2499/genome-robustness/logs/meta-card-%j.out
#SBATCH --error=/nfs/roberts/project/cpsc4710/cpsc4710_ch2499/genome-robustness/logs/meta-card-%j.err

set -euo pipefail
ROOT=/nfs/roberts/project/cpsc4710/cpsc4710_ch2499/genome-robustness
cd "$ROOT"
source .venv/bin/activate
mkdir -p logs

DATA_DIR="${DATA_DIR:-$ROOT/data/frozen/card_amr_binary_v1}"

python scripts/build_split_metadata.py \
  --raw-dir data/card_raw \
  --data-dir "$DATA_DIR" \
  --out-dir "$DATA_DIR"

echo
echo "--- sanity: group counts in the test sidecar ---"
python - "$DATA_DIR" <<'PY'
import csv, sys
from collections import Counter
from pathlib import Path
d = Path(sys.argv[1])
with (d / "test.meta.csv").open() as h:
    rows = list(csv.DictReader(h))
aro = {r["group"] for r in rows if r["label"] == "1"}
gen = {r["group"] for r in rows if r["label"] == "0"}
print(f"  {len(rows)} rows; {len(aro)} distinct ARO groups among positives; "
      f"control groups: {sorted(gen)}")
print(f"  unmatched: {sum(1 for r in rows if r['group'].endswith('unknown'))}")
print(f"  valid CDS: {sum(int(r['valid_cds']) for r in rows)} / {len(rows)}")
PY

echo "Metadata build complete ($(date -Is))"
