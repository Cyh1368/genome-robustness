#!/usr/bin/env python3
"""Build sidecar metadata for a frozen split.

The split CSVs carry only (sequence, label). Two things in the analysis plan
need more than that: the per-family bootstrap CIs need the CARD ARO term behind
each positive, and the codon-bias / organism-of-origin probe needs the source
genome behind each control.

The metadata deliberately goes in a *sidecar*, aligned by row index, and not in
extra columns of the split CSVs. DNABERT_2/finetune/train.py branches on the
column count:

    if len(data[0]) == 2:      # [text, label]         -> single-sequence classification
    elif len(data[0]) == 3:    # [text1, text2, label] -> sequence-PAIR classification

so adding a third column to train.csv would silently reinterpret the whole
dataset as sequence pairs. Keeping metadata out-of-band avoids that trap.

Reconstruction is by exact sequence match against the same raw inputs the
builder used, so it works on an already-frozen split without rebuilding it.

Usage:
    python scripts/build_split_metadata.py --raw-dir data/card_raw \
        --data-dir data/frozen/card_amr_binary_v1 --out-dir data/frozen/card_amr_binary_v1
"""
from __future__ import annotations

import argparse
import csv
import gzip
import io
import re
import sys
import tarfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_card_dataset import GENOMES, card_positives, fetch  # noqa: E402
from variants import is_valid_cds  # noqa: E402

SPLITS = ("train", "dev", "test")


def card_sequence_to_aro(raw_dir: Path) -> dict[str, str]:
    """Every CARD nucleotide sequence, mapped to its ARO term.

    card_positives() caps and length-filters, which would lose the sequences the
    builder kept under different thresholds, so read the archive unfiltered here.
    """
    archive = raw_dir / "card-data.tar.bz2"
    fetch("https://card.mcmaster.ca/latest/data", archive)
    mapping: dict[str, str] = {}
    with tarfile.open(archive, "r:bz2") as bundle:
        for name in sorted(n for n in bundle.getnames() if n.startswith("./nucleotide_fasta_")):
            with bundle.extractfile(name) as handle:
                text = io.TextIOWrapper(handle).read()
            header, chunk = None, []
            for line in text.splitlines() + [">"]:
                if line.startswith(">"):
                    if header is not None:
                        seq = re.sub("[^ACGT]", "", "".join(chunk).upper())
                        match = re.search(r"ARO:\d+", header)
                        if match and seq:
                            mapping.setdefault(seq, match.group(0))
                    header, chunk = line[1:], []
                else:
                    chunk.append(line)
    return mapping


def control_sequence_to_genome(raw_dir: Path) -> dict[str, str]:
    """Control CDS sequences mapped to the reference genome they came from.

    Genomes are visited in sorted order and the first match wins, so a gene
    conserved across two references gets a stable label.
    """
    mapping: dict[str, str] = {}
    from Bio import SeqIO

    for name in sorted(GENOMES):
        base = GENOMES[name]
        fna, gff = raw_dir / f"{name}.fna.gz", raw_dir / f"{name}.gff.gz"
        fetch(base + "_genomic.fna.gz", fna)
        fetch(base + "_genomic.gff.gz", gff)
        records = {r.id: r.seq for r in SeqIO.parse(gzip.open(fna, "rt"), "fasta")}
        for row in csv.reader(gzip.open(gff, "rt"), delimiter="\t"):
            if len(row) != 9 or row[2] != "CDS":
                continue
            sequence = records.get(row[0])
            if sequence is None:
                continue
            gene = sequence[int(row[3]) - 1: int(row[4])]
            if row[6] == "-":
                gene = gene.reverse_complement()
            text = re.sub("[^ACGT]", "", str(gene).upper())
            if 90 <= len(text) <= 2500:
                mapping.setdefault(text, f"genome:{name}")
    return mapping


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print("mapping CARD sequences to ARO terms…")
    aro_of = card_sequence_to_aro(args.raw_dir)
    print(f"  {len(aro_of)} distinct CARD sequences")
    print("mapping control CDS sequences to source genomes…")
    genome_of = control_sequence_to_genome(args.raw_dir)
    print(f"  {len(genome_of)} distinct control CDS sequences")

    for split in SPLITS:
        src = args.data_dir / f"{split}.csv"
        if not src.is_file():
            print(f"{split}: MISSING {src}", file=sys.stderr)
            return 1
        with src.open() as handle:
            rows = list(csv.DictReader(handle))

        out_path = args.out_dir / f"{split}.meta.csv"
        unmatched = 0
        with out_path.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["row", "label", "group", "length_nt", "valid_cds"])
            for i, row in enumerate(rows):
                seq = row["sequence"]
                if row["label"] == "1":
                    group = aro_of.get(seq, "ARO:unknown")
                else:
                    group = genome_of.get(seq, "genome:unknown")
                if group.endswith("unknown"):
                    unmatched += 1
                writer.writerow([i, row["label"], group, len(seq), int(is_valid_cds(seq))])

        groups = len({r["group"] for r in csv.DictReader(out_path.open())})
        print(f"{split}: {len(rows)} rows -> {out_path.name} "
              f"({groups} groups, {unmatched} unmatched)")
    print("\nMetadata is a sidecar on purpose: do not append these columns to "
          "the split CSVs, train.py reads a 3-column CSV as sequence pairs.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
