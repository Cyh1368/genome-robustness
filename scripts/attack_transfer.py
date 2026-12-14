#!/usr/bin/env python3
"""Do synonymous recodings that fool one model also fool another?

1. Run the greedy synonymous search of flip_distance.py against a SOURCE model and keep,
   for every gene it flips, the recoded sequence that flipped it (the "adversarial" copy).
2. For each of those genes build a matched control: the same number of synonymous edits,
   placed at random positions instead of chosen by the search.
3. Score the original, adversarial and control sequences with every TARGET model.
   A sequence "transfers" to a target if the target's prediction on it differs from the
   target's own prediction on the original gene.

Example:
    python scripts/attack_transfer.py \
        --source baseline=outputs/card_amr_binary_dnabert2 \
        --target contrastive=outputs/contrastive_lam1.0_p0.5_tau0.1 \
        --target ntv2=outputs/card_amr_binary_ntv2 \
        --data-dir data/frozen/card_amr_binary_v1 --out results/transfer_from_baseline.json
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import flip_distance as fd  # noqa: E402  (reuses the search helpers unchanged)
from variants import CODON_TABLE, SYNONYMS, recodable_positions  # noqa: E402
from variants import codons as split_codons  # noqa: E402


def name_and_path(text: str) -> tuple[str, str]:
    if "=" not in text:
        raise argparse.ArgumentTypeError("expected NAME=PATH")
    name, path = text.split("=", 1)
    return name, path


def load_model(path: str, max_length: int, device: str):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True, use_fast=True,
                                              model_max_length=max_length)
    model = AutoModelForSequenceClassification.from_pretrained(
        path, trust_remote_code=True).to(device)
    model.eval()
    return model, tokenizer


def greedy_search(model, tokenizer, keep, args, device):
    """Same search as flip_distance.py. Returns {row: (n_edits, flipping sequence)}."""
    anchor_seq = [s for _, s, _ in keep]
    anchor_pred, _ = fd.margins(model, tokenizer, anchor_seq, args.batch_size, device,
                                args.max_length)
    state = {row: seq for row, seq, _ in keep}
    used = {row: set() for row, _, _ in keep}
    active = list(range(len(keep)))
    found: dict[int, tuple[int, str]] = {}

    for step in range(1, args.budget + 1):
        if not active:
            break
        rng = random.Random(f"{args.seed}:greedy:{step}")
        texts, owner, plan = [], [], {}
        for n in active:
            row = keep[n][0]
            edits = fd.candidate_edits(state[row], used[row], args.candidates_per_step, rng)
            plan[n] = edits
            for pos, codon in edits:
                texts.append(fd.apply_edit(state[row], pos, codon))
                owner.append(n)
        if not texts:
            break
        cand_pred, cand_margin = fd.margins(model, tokenizer, texts, args.batch_size, device,
                                            args.max_length)
        by_seq = defaultdict(list)
        for j, n in enumerate(owner):
            by_seq[n].append(j)

        still = []
        for n in active:
            row = keep[n][0]
            js = by_seq.get(n, [])
            if not js:
                continue
            m = np.array([cand_margin[j] for j in js])
            p = np.array([cand_pred[j] for j in js])
            flipped = np.where(p != anchor_pred[n])[0]
            if len(flipped):
                pick = int(flipped[np.argmin(m[flipped])])
                found[row] = (step, texts[js[pick]])
                continue
            best = int(np.argmin(m))
            pos, codon = plan[n][best]
            state[row] = fd.apply_edit(state[row], pos, codon)
            used[row].add(pos)
            still.append(n)
        active = still
        print(f"  step {step:>2}/{args.budget}: {len(found)} flipped, "
              f"{len(active)} still unflipped", flush=True)
    return found


def random_synonymous(seq: str, n_edits: int, rng: random.Random) -> str:
    """`n_edits` synonymous substitutions at random recodable positions."""
    cods = split_codons(seq)
    positions = recodable_positions(seq)
    for p in rng.sample(positions, min(n_edits, len(positions))):
        alts = [c for c in SYNONYMS[CODON_TABLE[cods[p]]] if c != cods[p]]
        cods[p] = rng.choice(alts)
    return "".join(cods)


def cluster_ci(values: dict[str, np.ndarray], groups: list[str], reps: int, seed: int):
    """Mean of each 0/1 array, with a 95% interval from resampling whole gene clusters."""
    by_group = defaultdict(list)
    for i, g in enumerate(groups):
        by_group[g].append(i)
    clusters = [np.array(v) for v in by_group.values()]
    rng = np.random.default_rng(seed)
    draws = {k: [] for k in values}
    for _ in range(reps):
        pick = rng.integers(0, len(clusters), len(clusters))
        idx = np.concatenate([clusters[c] for c in pick])
        for k, v in values.items():
            draws[k].append(v[idx].mean())
    return {k: {"mean": float(v.mean()),
                "lo95": float(np.percentile(draws[k], 2.5)),
                "hi95": float(np.percentile(draws[k], 97.5))} for k, v in values.items()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=name_and_path, required=True, help="NAME=PATH")
    ap.add_argument("--target", type=name_and_path, action="append", default=[],
                    help="NAME=PATH, repeat for several targets")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--budget", type=int, default=12)
    ap.add_argument("--candidates-per-step", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-rows", type=int, default=None)
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--save-sequences", default=None,
                    help="optional CSV of the adversarial and control sequences")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    all_rows, keep = fd.load_valid_rows(Path(args.data_dir), args.split, args.max_rows)
    groups_all = fd.load_groups(Path(args.data_dir), args.split, len(all_rows))
    original = {row: seq for row, seq, _ in keep}
    label = {row: y for row, _, y in keep}
    print(f"{args.split}: {len(all_rows)} rows, {len(keep)} valid CDS")

    # ---- 1. attack the source model -----------------------------------------
    src_name, src_path = args.source
    print(f"--- searching against source model '{src_name}' ---", flush=True)
    model, tokenizer = load_model(src_path, args.max_length, device)
    found = greedy_search(model, tokenizer, keep, args, device)
    del model
    if device == "cuda":
        torch.cuda.empty_cache()

    rows = sorted(found)
    if not rows:
        print("the search flipped nothing; nothing to transfer")
        return 1
    orig_seqs = [original[r] for r in rows]
    adv_seqs = [found[r][1] for r in rows]
    n_edits = [found[r][0] for r in rows]
    # ---- 2. matched random control ------------------------------------------
    rand_seqs = [random_synonymous(original[r], found[r][0],
                                   random.Random(f"{args.seed}:transfer-rand:{r}")) for r in rows]
    groups = [groups_all[r] for r in rows]
    print(f"source flipped {len(rows)}/{len(keep)} genes "
          f"({len(rows) / len(keep):.4f}) within {args.budget} edits")

    # ---- 3. score every model on original / adversarial / control -----------
    preds, results = {}, {}
    for name, path in [args.source] + args.target:
        print(f"--- scoring with '{name}' ---", flush=True)
        model, tokenizer = load_model(path, args.max_length, device)
        p_orig, _ = fd.margins(model, tokenizer, orig_seqs, args.batch_size, device, args.max_length)
        p_adv, _ = fd.margins(model, tokenizer, adv_seqs, args.batch_size, device, args.max_length)
        p_rand, _ = fd.margins(model, tokenizer, rand_seqs, args.batch_size, device, args.max_length)
        del model
        if device == "cuda":
            torch.cuda.empty_cache()
        preds[name] = {"orig": p_orig, "adv": p_adv, "rand": p_rand}
        adv_flip = (p_adv != p_orig).astype(float)
        rand_flip = (p_rand != p_orig).astype(float)
        stats = cluster_ci({"adversarial_flip_rate": adv_flip, "random_flip_rate": rand_flip,
                            "difference": adv_flip - rand_flip},
                           groups, args.bootstrap, args.seed)
        stats["n"] = len(rows)
        results[name] = stats
        print(f"  {name}: adversarial {adv_flip.mean():.4f}  "
              f"matched random {rand_flip.mean():.4f}", flush=True)

    # Genes where the target originally agreed with the source, so that a flip on the
    # adversarial copy means the target was pushed across the same boundary.
    src_orig = preds[src_name]["orig"]
    for name, _ in args.target:
        agree = preds[name]["orig"] == src_orig
        results[name]["n_agree_on_original"] = int(agree.sum())
        if agree.any():
            results[name]["adversarial_flip_rate_given_agree"] = float(
                (preds[name]["adv"][agree] != preds[name]["orig"][agree]).mean())

    per_sequence = [{"row": r, "label": label[r], "group": groups_all[r], "n_edits": n_edits[k],
                     **{f"{name}_{kind}": int(preds[name][kind][k])
                        for name in preds for kind in ("orig", "adv", "rand")}}
                    for k, r in enumerate(rows)]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "created": datetime.now(timezone.utc).isoformat(),
        "source": src_name, "source_path": src_path,
        "targets": {n: p for n, p in args.target},
        "split": args.split, "budget": args.budget,
        "candidates_per_step": args.candidates_per_step, "seed": args.seed,
        "n_valid_cds": len(keep), "n_flipped_on_source": len(rows),
        "flipped_within_budget": len(rows) / len(keep),
        "mean_edits": float(np.mean(n_edits)),
        "models": results, "per_sequence": per_sequence}, indent=2) + "\n")
    print(json.dumps({"source": src_name, "n_flipped_on_source": len(rows),
                      "models": results}, indent=2))

    if args.save_sequences:
        with open(args.save_sequences, "w", newline="") as handle:
            w = csv.writer(handle)
            w.writerow(["row", "n_edits", "adversarial", "random_control"])
            for k, r in enumerate(rows):
                w.writerow([r, n_edits[k], adv_seqs[k], rand_seqs[k]])
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
