#!/usr/bin/env python3
"""Milestone M6: mine hard *positives* for contrastive training.

What the proposal asks for
    "Under a query budget, we will go codon by codon and keep synonymous
     substitutions that move embeddings the most (||h(x) - h(x+)||), then train on
     those."

Note the naming, because it is easy to get backwards. The mined objects are hard
POSITIVES: synonymous recodings -- same protein, so legitimately the same class --
that the current model nonetheless drifts away from in embedding space. Those are
exactly the pairs the contrastive term is failing to bind, so they are the pairs it
should be trained on. The hard *negative* needs no mining: the missense recoding is
hard by construction, being nearly the same string with a different protein.

Method
    For each training sequence, draw K synonymous recodings at the same p and score
    each by ||h(x) - h(x_k)||, with h the attention-masked mean of the last hidden
    layer. Keep the argmax as the hard positive. Candidate 0 is recorded separately
    as the random reference -- an unbiased single draw -- so the hard-vs-random
    comparison is best-of-K against a fair baseline rather than against a straw man.

    A one-shot ranking, deliberately not the greedy chained search in
    scripts/flip_distance.py. That one minimises the classification margin to find
    flips; this ranks by embedding displacement to find drift. Related, different
    targets, and the proposal specifies embedding displacement here.

Embeddings come from eval_robustness.encode, imported rather than reimplemented, so
shift magnitudes here are on the same scale as the M3 embedding-shift-rate numbers.
A local copy would have been free to drift and silently break that comparison.

Only train/dev are readable. --split test is rejected outright: mining is a
training-time step and reading test embeddings to shape training data would be
exactly the contamination the rest of the project is built to avoid.

Usage (see scripts/mine_card_hard_positives.sbatch):
    python scripts/mine_hard_positives.py \
        --model_path outputs/card_amr_binary_dnabert2 \
        --data_dir data/frozen/card_amr_binary_v1 --split train \
        --recoding_p 0.3 --candidates 32 --seed 0 \
        --output data/mined/train_hard_p0.3.tsv
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import transformers

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_robustness import encode                      # noqa: E402
from variants import (is_valid_cds, recodable_positions,   # noqa: E402
                          synonymous_recode)

# Same truncation length the model was trained and evaluated at.
MAX_LENGTH = 512


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--split", default="train", choices=["train", "dev"])
    ap.add_argument("--recoding_p", type=float, default=0.3)
    ap.add_argument("--candidates", type=int, default=32,
                    help="synonymous recodings scored per sequence (the query budget)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--output", required=True)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0, help="debug: first N rows only")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        args.model_path, model_max_length=MAX_LENGTH, padding_side="right",
        use_fast=True, trust_remote_code=True)
    # fp32 weights + autocast inside encode(); see its docstring for why a fp16
    # model breaks DNABERT-2's RoPE path.
    model = transformers.AutoModelForSequenceClassification.from_pretrained(
        args.model_path, trust_remote_code=True).to(device).eval()

    with open(Path(args.data_dir) / f"{args.split}.csv") as f:
        rows = list(csv.reader(f))[1:]
    if args.limit:
        rows = rows[:args.limit]
    seqs = [r[0] for r in rows]
    print(f"{args.split}: {len(seqs)} rows; K={args.candidates} candidates at p={args.recoding_p}")

    # Candidate 0 is the unbiased random reference; 1..K compete for the hard slot.
    cand_sets = []
    for i, seq in enumerate(seqs):
        if not is_valid_cds(seq):
            cand_sets.append(None)
            continue
        cand_sets.append([
            synonymous_recode(seq, args.recoding_p,
                              random.Random(f"{args.seed}:{i}:{k}"))
            for k in range(args.candidates)])
    n_valid = sum(c is not None for c in cand_sets)
    print(f"  {n_valid}/{len(seqs)} valid CDS mined; "
          f"{len(seqs) - n_valid} non-coding, passed through unchanged")

    # Flatten anchor + candidates into one stream. Batching the flat stream rather
    # than one batch per sequence is what makes this affordable: a per-sequence
    # batch of K+1=33 short sequences at 512-token padding leaves the GPU badly
    # underfilled, and the flat layout keeps every batch the same shape.
    flat: list[str] = []
    offsets: list[int] = []          # offsets[i] = index of seq i's anchor in flat
    for i, cands in enumerate(cand_sets):
        offsets.append(len(flat))
        if cands is None:
            flat.append(seqs[i])
        else:
            flat.append(seqs[i])
            flat.extend(cands)
    print(f"  {len(flat)} forward passes queued "
          f"({n_valid * (args.candidates + 1)} for mined rows)")

    _, embs = encode(model, tokenizer, flat, args.batch_size, str(device), MAX_LENGTH)
    print("  embeddings complete")

    # Score and select.
    hard_seqs, rand_shift, hard_shift = [], [], []
    hard_positions, spread = [], []
    n_hard_gt_rand = 0
    for i, cands in enumerate(cand_sets):
        if cands is None:
            hard_seqs.append(seqs[i])
            rand_shift.append(float("nan"))
            hard_shift.append(float("nan"))
            hard_positions.append([])
            continue
        base = embs[offsets[i]]
        shifts = [float(np.linalg.norm(base - embs[offsets[i] + 1 + k]))
                  for k in range(args.candidates)]
        best = int(np.argmax(shifts))
        hard_seqs.append(cands[best])
        rand_shift.append(shifts[0])
        hard_shift.append(shifts[best])
        spread.append(shifts[best] - shifts[0])
        # Which codons the winner edited -- for the proposal's case-study analysis.
        hard_positions.append(sorted({p for p in recodable_positions(seqs[i])
                                      if seqs[i][3 * p:3 * p + 3]
                                      != cands[best][3 * p:3 * p + 3]}))
        if shifts[best] > shifts[0]:
            n_hard_gt_rand += 1

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["index", "hard_positive", "random_shift", "hard_shift",
                    "n_edited_codons", "edited_codons"])
        for i in range(len(hard_seqs)):
            w.writerow([i, hard_seqs[i],
                        "" if np.isnan(rand_shift[i]) else f"{rand_shift[i]:.6f}",
                        "" if np.isnan(hard_shift[i]) else f"{hard_shift[i]:.6f}",
                        len(hard_positions[i]),
                        ";".join(map(str, hard_positions[i]))])

    rs = [v for v in rand_shift if np.isfinite(v)]
    hs = [v for v in hard_shift if np.isfinite(v)]
    stats = {
        "model_path": str(args.model_path), "data_dir": str(args.data_dir),
        "split": args.split, "recoding_p": args.recoding_p,
        "candidates": args.candidates, "seed": args.seed,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_rows": len(seqs), "n_mined": n_valid,
        "forward_passes": len(flat),
        "random_shift_mean": round(float(np.mean(rs)), 6),
        "random_shift_median": round(float(np.median(rs)), 6),
        "hard_shift_mean": round(float(np.mean(hs)), 6),
        "hard_shift_median": round(float(np.median(hs)), 6),
        "hard_over_random_mean_ratio": round(float(np.mean(hs) / np.mean(rs)), 6),
        "mean_best_minus_first": round(float(np.mean(spread)), 6),
        "frac_hard_beats_random": round(n_hard_gt_rand / n_valid, 6),
        "edited_codons_mean": round(float(np.mean([len(p) for p in hard_positions])), 3),
        "max_edited_codons": max([len(p) for p in hard_positions], default=0),
    }
    stats_path = out_path.with_suffix(".stats.json")
    stats_path.write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))
    print(f"wrote {out_path}\n      {stats_path}")


if __name__ == "__main__":
    main()
