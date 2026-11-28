#!/usr/bin/env python3
"""Report reading-frame status of each built split, split by class label.

Milestone 1 sanity check: the variant generators in variants.py are only defined
on valid coding sequences, so this says how many rows of each split can actually
be used for synonymous / frameshift / nonsense perturbation.

Usage:
    python scripts/audit_frames.py [data_dir]      # default: data/card_amr_binary
"""
from __future__ import annotations

import csv
import sys
from collections import Counter
from pathlib import Path

STOPS = {"TAA", "TAG", "TGA"}
STARTS = {"ATG", "GTG", "TTG"}


def status(seq: str) -> str:
    if len(seq) % 3:
        return "not_in_frame"
    codons = [seq[i:i + 3] for i in range(0, len(seq), 3)]
    if codons[0] not in STARTS:
        return "no_start"
    if codons[-1] not in STOPS:
        return "no_stop"
    if any(c in STOPS for c in codons[:-1]):
        return "internal_stop"
    return "valid"


def main(data_dir: Path) -> None:
    for split in ["train", "dev", "test"]:
        path = data_dir / f"{split}.csv"
        if not path.exists():
            print(f"{split}: MISSING ({path})")
            continue
        counts: Counter = Counter()
        with path.open() as handle:
            for row in csv.DictReader(handle):
                counts[(row["label"], status(row["sequence"]))] += 1
        total = sum(counts.values())
        print(f"\n{split} (n={total})")
        for (label, st), n in sorted(counts.items()):
            print(f"  label={label:>1}  {st:<14} {n:>5}  ({n / total:.1%})")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/card_amr_binary"))
