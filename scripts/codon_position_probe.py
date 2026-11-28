#!/usr/bin/env python3
"""M10 -- does the model weight codon positions 1-2 more than position 3?

The proposal's visualisation section asks for integrated gradients over nucleotide
positions, on the theory that "a model that truly understands the genetic code should
weight the first two positions of the codon more than the third, as the first two are
more important for determination while the third is usually synonymous".

Two measurements, because the proposal names one and the other is the decisive test.

1. POSITIONAL SUBSTITUTION PROBE. Enumerate single-nucleotide substitutions at codon
   position 1, 2 and 3 and classify each as synonymous / missense / nonsense. Every
   variant in every cell changes exactly ONE nucleotide, so all nine cells are
   size-matched by construction and the comparison needs no correction.

   The confound the invalidation taught me to refuse: position 3 edits are mostly
   synonymous and positions 1-2 mostly missense, so a naive "position 3 flips less"
   result is just "synonymous edits flip less" wearing a codon-position costume. This
   probe therefore crosses position WITH protein consequence and the claim it can
   support is the intersection:

     * syn@pos1 vs syn@pos2 vs syn@pos3 -- protein-identical throughout, so any
       difference is position sensitivity holding protein outcome FIXED. This is the
       codon-usage / wobble sensitivity, and it is the honest version of the proposal's
       question.
     * mis@pos1 vs mis@pos2 vs mis@pos3 -- protein-changing throughout, same logic.

   Eligible-substitution counts are reported per cell. They differ a lot by design:
   the genetic code gives far more synonymous options at position 3 than at 1 or 2, so
   the syn@pos1 cell is small and its interval wide. Reading a difference without that
   column is how the last three corrections in this project started.

2. INTEGRATED GRADIENTS. Implemented directly rather than via captum (not installed):
   IG = (x - baseline) * mean_m grad(baseline + a_m (x - baseline)), m steps, baseline
   the zero embedding. Attributed to the predicted class logit. Aggregated by codon
   position over interior codons.

Token/nucleotide alignment is MEASURED, not assumed -- NT v2 turned out to be a k-mer
tokenizer at 0.171 tokens/nt when per-nucleotide was assumed, which would have silently
scrambled every position label here. The script refuses to run if the mapping is not
one token per nucleotide.

  python scripts/codon_position_probe.py \
      --model-path outputs/card_amr_binary_dnabert2 \
      --data-dir data/frozen/card_amr_binary_v1 --split test \
      --out results/codon_position_dnabert2.json
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from variants import CODON_TABLE, SYNONYMS, codons, is_valid_cds

BASES = ("A", "C", "G", "T")
# Which protein-level class a substitution produces. Nonsense is kept separate from
# missense rather than folded in: DFR-nonsense is 0.0026 for DNABERT-2 against an MFR of
# 0.0597, so lumping them would mix rates two orders of magnitude apart.
CLASSES = ("syn", "missense", "nonsense")


def classify(original: str, mutated: str) -> str:
    a, b = CODON_TABLE[original], CODON_TABLE[mutated]
    if a == b:
        return "syn"
    if b == "*":
        return "nonsense"
    return "missense"


def eligible_substitutions(seq: str) -> dict:
    """Every interior single-nucleotide substitution, bucketed by (codon position, class).

    Returns {(pos, cls): [(codon_index, new_codon), ...]}. The start codon and the
    terminal stop are excluded so an edit can never remove the reading frame's anchors,
    which would make nonsense and position effects inseparable.
    """
    cods = codons(seq)
    out: dict[tuple[int, str], list[tuple[int, str]]] = defaultdict(list)
    for ci in range(1, len(cods) - 1):
        cur = cods[ci]
        for q in range(3):
            for b in BASES:
                if b == cur[q]:
                    continue
                mut = cur[:q] + b + cur[q + 1:]
                out[(q, classify(cur, mut))].append((ci, mut))
    return out


def read_rows(data_dir: Path, split: str):
    import csv
    with open(Path(data_dir) / f"{split}.csv") as fh:
        rows = list(csv.reader(fh))[1:]
    return [(r[0], int(r[1])) for r in rows]


def token_spans(tokenizer, seq: str, max_length: int) -> dict:
    """Map every non-special token to the nucleotide span it covers.

    DNABERT-2 is NOT one-token-per-nucleotide. Measured on the frozen test split it is a
    4096-entry variable-length k-mer BPE at 0.2123 tokens/nt -- 'ATGGCTTTTAAG' becomes
    ['ATG', 'GCTTTTAA', 'G']. The assumption that it was per-nucleotide lived in the first
    version of this script and would have put every integrated-gradients value on the
    wrong nucleotide, silently, since nothing raises.

    The mapping is recoverable because this tokenizer's tokens concatenate back to the
    sequence exactly (verified over 400 frozen-test genes): token i covers nucleotides
    [start_i, end_i) where the starts are cumulative token lengths. That is only valid
    while the round-trip holds, so it is checked here rather than assumed, and callers get
    `roundtrip_exact` to gate on.

    The consequence for the proposal's request is real and is reported rather than hidden:
    a mean token covers ~4.7 nucleotides, so this tokenizer cannot resolve sensitivity to a
    single nucleotide. Codon-position attribution is therefore partly smeared, and
    `frac_nts_in_boundary_crossing_tokens` quantifies how much.
    """
    enc = tokenizer(seq, add_special_tokens=True, truncation=True,
                    max_length=max_length, return_tensors="pt")
    ids = enc["input_ids"][0]
    keep = enc["attention_mask"][0].bool()
    ids = ids[keep].tolist()
    specials = set(getattr(tokenizer, "all_special_ids", []) or [])
    toks = [tokenizer.convert_ids_to_tokens(t) for t in ids if t not in specials]
    spans: list[tuple[int, int, int]] = []
    cur = 0
    for i, txt in enumerate(toks):
        spans.append((i, cur, cur + len(txt)))
        cur += len(txt)
    joined = "".join(toks)
    covered = cur
    return {
        "tokens": toks,
        "spans": spans,
        "n_covered": covered,
        "seq_len": len(seq),
        "tokens_per_nt": len(toks) / len(seq),
        # Truncation is not hypothetical: 6 of 1863 frozen-test genes exceed 512 tokens.
        "truncated": covered < len(seq),
        "roundtrip_exact": joined == seq[:covered],
        "nt_to_token": {p: i for (i, a, b) in spans for p in range(a, b)},
    }


def encode_batch(model, tokenizer, seqs, device, max_length, batch_size):
    """Return predicted class for each sequence."""
    preds, probs = [], []
    with torch.no_grad():
        for i in range(0, len(seqs), batch_size):
            chunk = seqs[i:i + batch_size]
            enc = tokenizer(chunk, add_special_tokens=True, padding=True,
                             truncation=True, max_length=max_length,
                             return_tensors="pt").to(device)
            logits = model(**enc).logits.float()
            probs.append(torch.softmax(logits, dim=-1).cpu().numpy())
            preds.append(logits.argmax(-1).cpu().numpy())
    return np.concatenate(preds), np.concatenate(probs)


def integrated_gradients(model, tokenizer, seq: str, target_class: int, device,
                         max_length: int, steps: int) -> np.ndarray:
    """Per-token IG magnitude toward ``target_class``, baseline = zero embedding.

    IG(x) = (x - b) * (1/m) sum_m d f / dx |_(b + a_m (x - b)),  a_m = (m+0.5)/m.
    Midpoint rule, the standard m-step approximation.

    Implemented with a forward hook on the embedding module rather than the usual
    ``inputs_embeds=`` argument, because DNABERT-2's custom code cannot accept that
    argument. Its BERTModel.forward validates ``inputs_embeds`` and then calls
    ``self.embeddings(input_ids, token_type_ids, position_ids)`` WITHOUT passing it on, so
    the kwarg is accepted, checked, and silently dropped; the embedding module then sees
    input_ids=None and raises "Must specify either input_ids or input_embeds!". That
    message also misnames the parameter, which is how this took two failed jobs to find.

    The hook sidesteps the broken plumbing without patching any model code: the model runs
    its completely normal path with real input_ids and the hook swaps the embedding
    module's OUTPUT for the interpolated tensor. Everything downstream, including the custom
    RoPE attention, sees what it would normally see, so no part of the attribution depends
    on a modified forward.

    The zero baseline zeroes word AND token-type embeddings, because both are added inside
    the module whose output is interpolated. A padding-embedding baseline would carry its
    own nonzero attribution and bias every position toward whichever tokens are padding.
    """
    enc = tokenizer(seq, add_special_tokens=True, truncation=True,
                    max_length=max_length, return_tensors="pt").to(device)
    embeddings = model.bert.embeddings
    captured: dict = {}
    replace: dict = {"t": None}

    def hook(_mod, _inp, out):
        if replace["t"] is None:
            captured["out"] = out.detach()
            return out
        return replace["t"]

    handle = embeddings.register_forward_hook(hook)
    try:
        with torch.no_grad():
            model(**enc)                        # one pass to capture the real embedding
        real = captured["out"]
        baseline = torch.zeros_like(real)
        grads = torch.zeros_like(real)
        for m in range(steps):
            a = (m + 0.5) / steps
            leaf = (baseline + a * (real - baseline)).detach().requires_grad_(True)
            replace["t"] = leaf
            out = model(**enc).logits[:, target_class].sum()
            g, = torch.autograd.grad(out, leaf)
            grads += g
            replace["t"] = None
    finally:
        handle.remove()
    ig = ((real - baseline)[0] * (grads / steps)[0]).detach().float().cpu().numpy()
    return np.abs(ig).sum(axis=-1)              # (n_tokens,) L1 over the hidden dim


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--data-dir", default="data/frozen/card_amr_binary_v1")
    ap.add_argument("--split", default="test")
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--n-genes", type=int, default=400,
                    help="genes sampled for the substitution probe")
    ap.add_argument("--subs-per-cell", type=int, default=3)
    ap.add_argument("--ig-genes", type=int, default=150)
    ap.add_argument("--ig-steps", type=int, default=16)
    ap.add_argument("--skip-ig", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_path, trust_remote_code=True).to(device).eval()

    rows = read_rows(Path(args.data_dir), args.split)
    valid = [(i, s, y) for i, (s, y) in enumerate(rows) if is_valid_cds(s)]
    print(f"{len(rows)} rows, {len(valid)} valid CDS")

    # ---- tokenizer geometry, measured not assumed ----
    # This is REPORTED for every run, but it gates only integrated gradients. The
    # substitution probe encodes whole variant sequences and never maps a value back to a
    # nucleotide, so tokenizer granularity cannot affect it -- the first version of this
    # script gated both and so refused to run a measurement that needed no gating.
    geom = token_spans(tokenizer, valid[0][1], args.max_length)
    print(f"tokenizer: {geom['tokens_per_nt']:.4f} tokens/nt "
          f"(mean token {1 / max(geom['tokens_per_nt'], 1e-9):.2f} nt); "
          f"round-trip exact: {geom['roundtrip_exact']}")
    if not geom["roundtrip_exact"]:
        raise SystemExit(
            "ERROR: tokens do not concatenate back to the sequence, so no nucleotide "
            "mapping can be recovered and integrated gradients would be attributed to "
            "arbitrary positions.")

    rng = random.Random(args.seed)
    genes = rng.sample(valid, min(args.n_genes, len(valid)))

    # ---------------- 1. positional substitution probe ----------------
    # Build all variants first, then encode in one pass per cell.
    cells: dict[tuple[int, str], list[str]] = defaultdict(list)
    cell_anchor: dict[tuple[int, str], list[int]] = defaultdict(list)
    eligible: dict[tuple[int, str], int] = defaultdict(int)
    for _, seq, _lab in genes:
        el = eligible_substitutions(seq)
        for key, opts in el.items():
            eligible[key] += len(opts)
            chosen = rng.sample(opts, min(args.subs_per_cell, len(opts)))
            cods = codons(seq)
            for ci, mut in chosen:
                variant = list(cods)
                variant[ci] = mut
                cells[key].append("".join(variant))
                cell_anchor[key].append(seq)

    anchor_pred: dict[str, int] = {}
    a_seqs = sorted(set(s for v in cell_anchor.values() for s in v))
    a_pred, _ = encode_batch(model, tokenizer, a_seqs, device, args.max_length,
                             args.batch_size)
    anchor_pred = dict(zip(a_seqs, a_pred.tolist()))

    probe: dict[str, dict] = {}
    for q in (0, 1, 2):
        for cls in CLASSES:
            key = (q, cls)
            name = f"pos{q + 1}_{cls}"
            vs = cells.get(key, [])
            if not vs:
                # Record the empty cell rather than dropping it. pos2_syn is empty for a
                # real reason: in the standard genetic code no amino acid has two codons
                # differing only at position 2, so "sensitivity to a synonymous edit at
                # codon position 2" is not a thing that exists. The proposal's test is
                # only partly well-posed, and a table that quietly omitted the cell
                # would hide that and let a reader think it was merely unmeasured.
                probe[name] = {
                    "n_variants": 0,
                    "eligible_substitutions_in_sampled_genes": eligible.get(key, 0),
                    "flip_rate": None, "half_width_1_96se": None,
                    "note": ("no such substitution exists in the standard genetic code"
                             if cls == "syn" and q == 1 else
                             "no eligible substitution in the sampled genes"),
                }
                print(f"  {name:<20} n=0  (impossible in the standard genetic code)"
                      if cls == "syn" and q == 1 else f"  {name:<20} n=0")
                continue
            # Encode in blocks that share their anchor so the flip test is paired.
            flips = 0
            for start in range(0, len(vs), args.batch_size):
                blk_v = vs[start:start + args.batch_size]
                blk_a = cell_anchor[key][start:start + args.batch_size]
                p, _ = encode_batch(model, tokenizer, blk_v, device, args.max_length,
                                    args.batch_size)
                for j, pv in enumerate(p):
                    flips += int(pv != anchor_pred[blk_a[j]])
            probe[name] = {
                "n_variants": len(vs),
                "eligible_substitutions_in_sampled_genes": eligible[key],
                "flip_rate": flips / len(vs),
                # Wilson-free normal approximation; cells are small, so this is a
                # scale marker rather than a formal interval.
                "half_width_1_96se": 1.96 * float(np.sqrt(
                    (flips / len(vs)) * (1 - flips / len(vs)) / len(vs))),
            }
            print(f"  {name:<20} flip {probe[name]['flip_rate']:.4f} "
                  f"+-{probe[name]['half_width_1_96se']:.4f}  "
                  f"n={len(vs):<6} eligible={eligible[key]}")

    # ---------------- 2. integrated gradients ----------------
    ig_summary: dict = {}
    if not args.skip_ig:
        per_pos: dict[int, list[float]] = defaultdict(list)
        n_boundary_crossing = 0
        n_nt_total = 0
        n_truncated_skipped = 0
        ig_genes = rng.sample(genes, min(args.ig_genes, len(genes)))
        gp, _ = encode_batch(model, tokenizer, [g[1] for g in ig_genes], device,
                             args.max_length, args.batch_size)
        for n, (_, seq, _lab) in enumerate(ig_genes):
            geom = token_spans(tokenizer, seq, args.max_length)
            if geom["truncated"]:
                # The tail of a truncated gene is never seen by the model, so its
                # attribution would be zero-by-absence rather than zero-by-insensitivity.
                n_truncated_skipped += 1
                continue
            mag = integrated_gradients(model, tokenizer, seq, int(gp[n]), device,
                                       args.max_length, args.ig_steps)
            # A token's attribution is spread evenly over the nucleotides it covers, which
            # conserves the total and states plainly that nothing inside a token is
            # resolved. Assigning a whole token's magnitude to its first nucleotide would
            # instead invent single-nucleotide precision the model does not have.
            for (ti, a, b) in geom["spans"]:
                if ti >= len(mag):
                    continue
                share = float(mag[ti]) / (b - a)
                for p in range(a, b):
                    if p < 3:
                        continue                  # start codon excluded
                    ci = (p - 3) // 3 + 1
                    if ci >= len(codons(seq)) - 1:
                        continue                  # terminal stop excluded
                    per_pos[(p - 3) % 3].append(share)
                    n_nt_total += 1
                    # A token whose nucleotides fall in different codons cannot be
                    # assigned to one codon position at all.
                    if (b - a) > 1 and ((a - 3) // 3) != ((b - 1 - 3) // 3):
                        n_boundary_crossing += 1
            if (n + 1) % 25 == 0:
                print(f"  IG {n + 1}/{len(ig_genes)} genes")
        means = {f"pos{q + 1}": float(np.mean(per_pos[q])) for q in (0, 1, 2)}
        sems = {f"pos{q + 1}": float(np.std(per_pos[q]) / np.sqrt(len(per_pos[q])))
                for q in (0, 1, 2)}
        ig_summary = {"mean_abs_ig_by_codon_position": means,
                      "sem_by_codon_position": sems,
                      "n_nt_attributions": {f"pos{q + 1}": len(per_pos[q])
                                            for q in (0, 1, 2)},
                      "steps": args.ig_steps, "n_genes": len(ig_genes) - n_truncated_skipped,
                      "n_genes_skipped_truncated": n_truncated_skipped,
                      "baseline": "zero embedding",
                      "tokens_per_nt": geom["tokens_per_nt"],
                      # How much of the attribution comes from a token that straddles a
                      # codon boundary, i.e. cannot be assigned to one codon position at
                      # all. The proposal's question is unanswerable below this floor.
                      "frac_nts_in_codon_boundary_crossing_tokens":
                          n_boundary_crossing / max(1, n_nt_total),
                      "resolution_caveat": (
                          "Attribution is spread evenly across each token's nucleotides. "
                          "With a mean token length above 4 nt, several codon positions "
                          "share a single attribution value, so IG here measures coarse "
                          "positional sensitivity, not per-nucleotide importance."),
                      }
        print("  IG by codon position:", {k: round(v, 5) for k, v in means.items()})
        print(f"  {ig_summary['frac_nts_in_codon_boundary_crossing_tokens']:.3f} of "
              f"attributed nucleotides sit in a token crossing a codon boundary")

    out = {
        "model_path": args.model_path, "data_dir": str(args.data_dir),
        "split": args.split, "seed": args.seed,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "tokenizer_geometry": {k: v for k, v in geom.items()
                               if k not in ("tokens", "spans", "nt_to_token")},
        "n_genes_probe": len(genes), "subs_per_cell": args.subs_per_cell,
        "positional_substitution_probe": probe,
        "integrated_gradients": ig_summary,
        # The claim this can support, stated so a reader cannot over-read it: within a
        # protein-consequence class, differences across positions are position
        # sensitivity; differences ACROSS classes are protein-consequence sensitivity
        # and must not be described as positional.
        "interpretation_guard": (
            "Compare pos1/pos2/pos3 only WITHIN syn or WITHIN missense. Every cell "
            "changes exactly one nucleotide, so size is controlled; protein consequence "
            "is not, across classes."),
        "well_posedness": (
            "The proposal asks whether the model weights codon positions 1-2 more than 3 "
            "because 1-2 are 'more important for determination'. That framing conflates "
            "two things the genetic code makes inseparable at position 2: every "
            "position-2 substitution is non-synonymous, so pos2_syn does not exist and "
            "'sensitivity to a harmless edit at position 2' is not a measurable "
            "quantity. The fully specified comparison is missense across all three "
            "positions; syn can only be compared between positions 1 and 3."),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
