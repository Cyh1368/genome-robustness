#!/usr/bin/env python3
"""Milestone M4: minimum flip distance under synonymous-only edits.

For each valid coding sequence in the split, find the smallest number of
synonymous codon substitutions that changes the model's prediction. The search
is greedy and DeepFool-flavoured: at each step every candidate edit costs one
substitution, so the cheapest descent is the candidate that reduces the
classification margin the most. Search stops when the prediction flips or when
the query budget runs out; censored sequences are reported as such rather than
dropped, because "could not be flipped in 16 edits" is the interesting result.

Why a random control is included and is not optional. A flip distance of 3 says
nothing on its own: if 3 random synonymous substitutions already flip the
prediction half the time, greedy finding a path of length 3 is not evidence of a
nearby boundary in a *directed* sense. So the same sequences are also pushed
through `n` random synonymous substitutions for n = 1..budget, and the greedy
curve is reported against that baseline. The quantity that means something is
the gap between them.

Margin convention: m(x) = logit[predicted] - logit[other]. The prediction flips
when the argmax changes, which for two classes is m(x) < 0 relative to the
anchor's predicted class.

Only the split passed in is read, and mining-style use of this script must point
at the train split; see --split.

Usage:
    python scripts/flip_distance.py \
        --model-path outputs/card_amr_binary_dnabert2 \
        --data-dir data/frozen/card_amr_binary_v1 \
        --split test --budget 16 --candidates-per-step 24 \
        --out results/flip_distance_dnabert2_card_test.json
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from variants import (  # noqa: E402
    SYNONYMS,
    CODON_TABLE,
    codons as split_codons,
    is_valid_cds,
    recodable_positions,
)


def load_valid_rows(data_dir: Path, split: str, max_rows=None):
    with (data_dir / f"{split}.csv").open() as handle:
        rows = [(r["sequence"], int(r["label"])) for r in csv.DictReader(handle)]
    keep = [(i, s, y) for i, (s, y) in enumerate(rows) if is_valid_cds(s)]
    if max_rows:
        keep = keep[:max_rows]
    return rows, keep


def load_groups(data_dir: Path, split: str, n_rows: int):
    path = data_dir / f"{split}.meta.csv"
    groups = [f"row{i}" for i in range(n_rows)]
    if path.is_file():
        with path.open() as handle:
            for rec in csv.DictReader(handle):
                i = int(rec["row"])
                if i < n_rows:
                    groups[i] = rec["group"]
    return groups


def candidate_edits(seq: str, used: set[int], limit: int, rng: random.Random):
    """(position, new_codon) pairs not yet applied, subsampled to `limit`."""
    cods = split_codons(seq)
    positions = [p for p in recodable_positions(seq) if p not in used]
    if not positions:
        return []
    chosen = positions if len(positions) <= limit else rng.sample(positions, limit)
    edits = []
    for p in chosen:
        current = cods[p]
        alts = [c for c in SYNONYMS[CODON_TABLE[current]] if c != current]
        if alts:
            edits.append((p, rng.choice(alts)))
    return edits


def apply_edit(seq: str, pos: int, codon: str) -> str:
    cods = split_codons(seq)
    cods[pos] = codon
    return "".join(cods)


@torch.no_grad()
def margins(model, tokenizer, texts, batch_size, device, max_length):
    """(predicted class, margin = logit[pred] - logit[other]) per sequence."""
    preds, margs = [], []
    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        enc = tokenizer(batch, return_tensors="pt", padding="longest",
                        max_length=max_length, truncation=True)
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.autocast(device_type=device, dtype=torch.float16,
                            enabled=device == "cuda"):
            logits = model(**enc).logits.float()
        prob = logits.argmax(-1)
        other = 1 - prob if logits.shape[1] == 2 else None
        if logits.shape[1] == 2:
            m = logits.gather(1, prob[:, None]).squeeze(1) \
                - logits.gather(1, other[:, None]).squeeze(1)
        else:  # defensive: generic top1-minus-top2 margin
            top2 = logits.topk(2, dim=-1).values
            m = top2[:, 0] - top2[:, 1]
        preds.append(prob.cpu().numpy())
        margs.append(m.cpu().numpy())
    return np.concatenate(preds), np.concatenate(margs)


def cluster_flip_ci(flipped: dict[int, int], groups, idx_rows, reps=2000, seed=0):
    """CI on the fraction of sequences flipped within budget, clustered by family."""
    by_group: dict[str, list[int]] = defaultdict(list)
    for i in idx_rows:
        by_group[groups[i]].append(i)
    keys = np.array(sorted(by_group))
    rng = np.random.default_rng(seed)
    n = len(keys)
    vals = []
    for _ in range(reps):
        chosen = keys[rng.integers(0, n, n)]
        idx = [i for key in chosen for i in by_group[key]]
        if idx:
            vals.append(float(np.mean([flipped[i] for i in idx])))
    if not vals:
        return None
    return {"lo95": float(np.percentile(vals, 2.5)), "hi95": float(np.percentile(vals, 97.5))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--split", default="test",
                    help="test for reporting; use train for mining, never test")
    ap.add_argument("--budget", type=int, default=12, help="max substitutions per sequence")
    ap.add_argument("--candidates-per-step", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-rows", type=int, default=None)
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True,
                                              use_fast=True, model_max_length=args.max_length)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_path, trust_remote_code=True).to(device)
    model.eval()

    all_rows, keep = load_valid_rows(Path(args.data_dir), args.split, args.max_rows)
    groups = load_groups(Path(args.data_dir), args.split, len(all_rows))
    labels = {t[0]: t[2] for t in keep}
    print(f"{args.split}: {len(all_rows)} rows, {len(keep)} valid CDS searched")

    # ---- anchor predictions and margins -------------------------------------
    anchor_seq = [s for _, s, _ in keep]
    anchor_pred, anchor_margin = margins(model, tokenizer, anchor_seq,
                                         args.batch_size, device, args.max_length)

    # ---- greedy search, batched across sequences ----------------------------
    # keep entries are (row_index, sequence, label); index state by row index.
    state = {t[0]: t[1] for t in keep}
    used: dict[int, set[int]] = {t[0]: set() for t in keep}
    active = [n for n in range(len(keep))]
    base_pred = {n: int(anchor_pred[n]) for n in range(len(keep))}
    base_margin = {n: float(anchor_margin[n]) for n in range(len(keep))}
    distance: dict[int, int | None] = {}
    per_seq: list[dict] = []
    queries = len(anchor_seq)

    for step in range(1, args.budget + 1):
        if not active:
            break
        rng = random.Random(f"{args.seed}:greedy:{step}")
        texts, index = [], []
        plan: dict[int, list[tuple[int, str]]] = {}
        for n in active:
            i = keep[n][0]
            edits = candidate_edits(state[i], used[i], args.candidates_per_step, rng)
            plan[n] = edits
            for pos, codon in edits:
                texts.append(apply_edit(state[i], pos, codon))
                index.append(n)
        if not texts:
            break
        # Candidates are one flat list; batch them at the full batch size rather
        # than one batch per sequence, which is what makes a 12-step search over
        # 1.8k sequences finish in minutes rather than hours.
        cand_pred, cand_margin = margins(model, tokenizer, texts,
                                         args.batch_size, device, args.max_length)
        queries += len(texts)

        by_seq: dict[int, list[int]] = defaultdict(list)
        for j, n in enumerate(index):
            by_seq[n].append(j)

        still = []
        for n in active:
            i = keep[n][0]
            js = by_seq.get(n, [])
            if not js:
                continue
            margins_here = np.array([cand_margin[j] for j in js])
            preds_here = np.array([cand_pred[j] for j in js])
            flipped = np.where(preds_here != base_pred[n])[0]
            if len(flipped):
                # among flipping candidates take the one that descended furthest
                pick = int(flipped[np.argmin(margins_here[flipped])])
                distance[n] = step
                per_seq.append({"row": i, "label": labels[i], "group": groups[i],
                                "distance": step, "censored": False,
                                "final_margin": float(margins_here[pick]),
                                "base_margin": base_margin[n]})
                continue
            best = int(np.argmin(margins_here))
            pos, codon = plan[n][best]
            state[i] = apply_edit(state[i], pos, codon)
            used[i].add(pos)
            base_margin[n] = float(margins_here[best])
            still.append(n)
        active = still
        print(f"  step {step:>2}/{args.budget}: {len(active)} sequences still unflipped"
              f"  (queries so far {queries})", flush=True)

    for n in active:
        i = keep[n][0]
        distance[n] = None
        per_seq.append({"row": i, "label": labels[i], "group": groups[i],
                        "distance": None, "censored": True,
                        "final_margin": base_margin[n], "base_margin": base_margin[n]})

    # ---- random control: n random synonymous substitutions, no search -------
    random_flip: dict[int, list[int]] = defaultdict(list)
    for n, (i, seq, _) in enumerate(keep):
        for d in range(1, args.budget + 1):
            # Exactly d random synonymous substitutions, sampled independently
            # for each d: this is the flip rate a *directed* search has to beat.
            rng = random.Random(f"{args.seed}:rand:{i}:{d}")
            cods = split_codons(seq)
            positions = recodable_positions(seq)
            k = min(d, len(positions))
            for p in rng.sample(positions, k):
                alts = [c for c in SYNONYMS[CODON_TABLE[cods[p]]] if c != cods[p]]
                cods[p] = rng.choice(alts)
            random_flip[d].append("".join(cods))
    rand_flip_rate: dict[int, float] = {}
    for d in range(1, args.budget + 1):
        p, _ = margins(model, tokenizer, random_flip[d], args.batch_size, device, args.max_length)
        rand_flip_rate[d] = float(np.mean(p != anchor_pred))
        queries += len(random_flip[d])

    # ---- summarise ----------------------------------------------------------
    idx_rows = [keep[n][0] for n in range(len(keep))]
    flipped01 = {keep[n][0]: int(distance.get(n) is not None) for n in range(len(keep))}
    dists = [d for d in distance.values() if d is not None]

    def dist_stats(subset_rows):
        ds = [r["distance"] for r in per_seq if r["row"] in subset_rows and not r["censored"]]
        tot = [r for r in per_seq if r["row"] in subset_rows]
        return {
            "n": len(tot),
            "flipped": len(ds),
            "flip_fraction": len(ds) / len(tot) if tot else float("nan"),
            "median_distance": float(np.median(ds)) if ds else None,
            "mean_distance": float(np.mean(ds)) if ds else None,
            "distance_histogram": {str(k): int(v) for k, v in sorted(Counter(ds).items())},
        }

    result = {
        "model_path": str(args.model_path),
        "data_dir": str(args.data_dir),
        "split": args.split,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": args.seed,
        "budget": args.budget,
        "candidates_per_step": args.candidates_per_step,
        "n_valid_cds": len(keep),
        "gpu_queries": queries,
        # Randomized greedy: only candidates_per_step of each sequence's recodable
        # positions are tried per step, so a missed better edit is possible. This
        # fraction makes the size of that approximation explicit.
        "candidate_coverage_per_step": {
            f"mean_recodable": float(np.mean([len(recodable_positions(s))
                                              for _, s, _ in keep])),
            "fraction_tried": args.candidates_per_step
            / max(1.0, float(np.mean([len(recodable_positions(s)) for _, s, _ in keep]))),
        },
        "flipped_within_budget": float(np.mean([flipped01[i] for i in idx_rows])),
        "distance_histogram": {str(k): int(v) for k, v in sorted(Counter(dists).items())},
        "median_distance_among_flipped": float(np.median(dists)) if dists else None,
        "mean_distance_among_flipped": float(np.mean(dists)) if dists else None,
        "random_synonymous_flip_rate": {str(k): v for k, v in rand_flip_rate.items()},
        "greedy_minus_random_at_each_d": {
            str(d): (float(np.mean([1 if (distance.get(n) is not None
                          and distance[n] <= d) else 0 for n in range(len(keep))]))
                     - rand_flip_rate[d])
            for d in range(1, args.budget + 1)},
        "by_label": {str(lab): dist_stats({r["row"] for r in per_seq if r["label"] == lab})
                     for lab in sorted(set(labels.values()))},
        "per_sequence": per_seq,
    }
    if args.bootstrap:
        result["flip_fraction_bootstrap95"] = cluster_flip_ci(
            flipped01, groups, idx_rows, args.bootstrap, args.seed)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")

    summary = {k: v for k, v in result.items() if k != "per_sequence"}
    print(json.dumps(summary, indent=2))
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
