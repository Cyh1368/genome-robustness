#!/bin/bash
# Milestone 1: build the leakage-aware CARD AMR binary dataset.
#
# Requires the virtualenv from scripts/bootstrap_env.sbatch.
#
#   sbatch --wait scripts/bootstrap_env.sbatch
#   sbatch --wait scripts/stage_card_dnabert2.sbatch
#
# Downloads (cached under data/card_raw, safe to re-run):
#   * CARD nucleotide reference archive  https://card.mcmaster.ca/latest/data
#   * four NCBI RefSeq reference genomes (.fna.gz + .gff.gz)
# Writes data/card_amr_binary/{train,dev,test}.csv with header "sequence,label".
# The canonical frozen copy lives in data/frozen/card_amr_binary_v1; downstream
# jobs read that, not this output. See scripts/freeze_dataset.py.
#SBATCH --job-name=stage-card-data
#SBATCH --partition=day
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/nfs/roberts/project/cpsc4710/cpsc4710_ch2499/genome-robustness/logs/stage-card-%j.out
#SBATCH --error=/nfs/roberts/project/cpsc4710/cpsc4710_ch2499/genome-robustness/logs/stage-card-%j.err

set -euo pipefail
ROOT=/nfs/roberts/project/cpsc4710/cpsc4710_ch2499/genome-robustness
cd "$ROOT"
source .venv/bin/activate
mkdir -p data/card_raw data/card_amr_binary logs

# The canonical split. Rebuilding must reproduce it byte for byte; if the
# checksums below ever fail, the builder or the raw inputs drifted and every
# downstream number would silently move.

python -c 'import Bio' || pip install --no-cache-dir -r requirements.txt

python scripts/prepare_card_dataset.py --raw-dir data/card_raw --output-dir data/card_amr_binary

if [ -f "results/dataset_manifest_card_amr_binary_v1.json" ]; then
  echo
  echo "--- checking rebuild against the frozen manifest ---"
  python scripts/freeze_dataset.py verify --version card_amr_binary_v1 --data-dir data/card_amr_binary
fi

python - <<'PY'
import csv
expected = {"train": 8802, "dev": 1886, "test": 1888}
for split, want in expected.items():
    path = f"data/card_amr_binary/{split}.csv"
    with open(path) as handle:
        rows = list(csv.DictReader(handle))
    pos = sum(1 for r in rows if r["label"] == "1")
    neg = sum(1 for r in rows if r["label"] == "0")
    print(f"{split}: {len(rows)} rows ({pos} CARD positives, {neg} controls)")
    assert len(rows) == want, f"{split}: expected {want} rows, got {len(rows)}"
    assert pos == neg, f"{split}: classes are unbalanced ({pos} vs {neg})"
print("Staging complete and consistent with the reported split.")
PY
