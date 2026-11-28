#!/usr/bin/env python3
"""Report reading-frame status of the raw CARD positives.

Answers the Milestone 1 question "how much of CARD survives the coding-sequence
filter?" before any dataset is written.  Reads the same archive the dataset
builder reads, so it must run after (or instead of) the download step.

Usage:
    python scripts/audit_card_frames.py [raw_dir]        # default: data/card_raw
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_card_dataset import card_positives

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


def main(raw_dir: Path) -> None:
    pos = card_positives(raw_dir)
    counts = Counter(status(s) for _, s in pos)
    total = sum(counts.values())
    print(f"CARD positives (length-filtered, <=20 per ARO): {total}")
    for st, n in counts.most_common():
        print(f"  {st:<14} {n:>5}  ({n / total:.1%})")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/card_raw"))
