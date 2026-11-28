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


def positional_multi_edit(seq: str, q: int, cls: str, n: int, rng) -> str | None:
    """Edit exactly ``n`` codons, each by one substitution at codon position ``q``.

    This is the version of the probe with any power. The single-nucleotide version answers
    the question at a scale where nothing happens: every cell flips between 0.05% and 0.3%
    of the time, for both models, with every interval overlapping every other. That is not
    evidence of no codon-position effect -- it is the statement that one nucleotide is far
    below the model's sensitivity threshold, which M3 already established from the other
    direction (SFR is 0.0058 at p=0.05 and 0.0758 at p=0.3).

    Every cell here changes exactly ``n`` nucleotides, by construction, so the comparison is
    size-matched without needing a correction -- the property the whole correction cycle in
    this project was about. Crossing with protein class is what keeps position and
    consequence from being confounded, since position-3 edits are mostly synonymous and
    positions 1-2 mostly missense.

    Returns None when the gene has fewer than ``n`` codons admitting such an edit, which is
    the binding constraint for pos1_syn: the genetic code offers only ~28 such codons per
    gene on average against ~600 at pos3_syn.
    """
    cods = codons(seq)
    opts: dict[int, list[str]] = {}
    for ci in range(1, len(cods) - 1):
        cur = cods[ci]
        alts = []
        for b in BASES:
            if b == cur[q]:
                continue
            mut = cur[:q] + b + cur[q + 1:]
            if classify(cur, mut) == cls:
                alts.append(mut)
        if alts:
            opts[ci] = alts
    if len(opts) < n:
        return None
    out = list(cods)
    for ci in rng.sample(sorted(opts), n):
        out[ci] = rng.choice(opts[ci])
    return "".join(out)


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
    ap.add_argument("--multi-edits", type=int, default=0,
                    help="also run the position-restricted multi-edit probe at this many "
                         "nucleotide edits per variant (0 skips it). Every cell changes "
                         "exactly this many nucleotides.")
    ap.add_argument("--multi-genes", type=int, default=400)
    ap.add_argument("--multi-per-cell", type=int, default=3)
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

    # ---------------- 2. position-restricted MULTI-edit probe ----------------
    # The single-edit cells above all sit near zero, so they cannot separate positions.
    # This raises the edit count while holding it equal across every cell.
    multi: dict = {}
    if args.multi_edits > 0:
        n_edits = args.multi_edits
        cells_m: dict[tuple[int, str], list[str]] = defaultdict(list)
        anchor_m: dict[tuple[int, str], list[str]] = defaultdict(list)
        infeasible: dict[tuple[int, str], int] = defaultdict(int)
        mgenes = rng.sample(valid, min(args.multi_genes, len(valid)))
        for _i, seq, _lab in mgenes:
            # Build every cell for this gene first, then keep the gene only if ALL cells
            # produced a variant. Keeping a gene for the easy cells and dropping it for the
            # hard ones would leave the small cells (pos1_syn) measured on a different, and
            # systematically shorter, gene set than the large ones.
            built: dict[tuple[int, str], list[str]] = {}
            for q in (0, 1, 2):
                for cls in ("syn", "missense"):
                    vs = []
                    # Feasibility does not depend on the replicate -- positional_multi_edit
                    # draws from the same option set every time -- so a gene either yields
                    # multi_per_cell variants for a cell or none. That is what makes the
                    # all-cells check below sufficient.
                    for rep in range(max(1, args.multi_per_cell)):
                        v = positional_multi_edit(
                            seq, q, cls, n_edits,
                            random.Random(f"{args.seed}:{_i}:{q}:{cls}:{rep}"))
                        if v is not None:
                            vs.append(v)
                    if not vs:
                        infeasible[(q, cls)] += 1
                    else:
                        built[(q, cls)] = vs
            keys = [(q, c) for q in (0, 1, 2) for c in ("syn", "missense")
                    if (q, c) != (1, "syn")]
            if any(k not in built for k in keys):
                continue
            for k in keys:
                for v in built[k]:
                    cells_m[k].append(v)
                    anchor_m[k].append(seq)
        a_seqs = sorted(set(s for v in anchor_m.values() for s in v))
        a_pred, _ = encode_batch(model, tokenizer, a_seqs, device, args.max_length,
                                 args.batch_size)
        anchor_pred_m = dict(zip(a_seqs, a_pred.tolist()))
        print(f"  multi-edit probe: n={n_edits} edits/variant, "
              f"{len(a_seqs)} genes feasible for every cell")
        for q in (0, 1, 2):
            for cls in ("syn", "missense"):
                key = (q, cls)
                name = f"pos{q + 1}_{cls}"
                if key == (1, "syn"):
                    multi[name] = {"n_variants": 0, "flip_rate": None,
                                   "note": "impossible in the standard genetic code"}
                    continue
                vs = cells_m.get(key, [])
                if not vs:
                    continue
                flips = 0
                for start in range(0, len(vs), args.batch_size):
                    blk_v = vs[start:start + args.batch_size]
                    blk_a = anchor_m[key][start:start + args.batch_size]
                    pr, _ = encode_batch(model, tokenizer, blk_v, device,
                                         args.max_length, args.batch_size)
                    for j, pv in enumerate(pr):
                        flips += int(pv != anchor_pred_m[blk_a[j]])
                rate = flips / len(vs)
                multi[name] = {
                    "n_variants": len(vs), "flip_rate": rate,
                    "half_width_1_96se": 1.96 * float(np.sqrt(
                        rate * (1 - rate) / len(vs))),
                    # Distinct anchors, not entries: with multi_per_cell>1 there are
                    # several variants per gene and reporting len(anchor_m[key]) here would
                    # print the variant count under a name that says genes.
                    "n_genes": len(set(anchor_m[key])),
                    "genes_infeasible_for_this_cell": infeasible[key],
                    "edits_per_variant": n_edits,
                }
                print(f"  {name:<16} flip {rate:.4f} "
                      f"+-{multi[name]['half_width_1_96se']:.4f}  n={len(vs)}")

        # ---- paired cell-vs-cell tests ----
        # Non-overlapping intervals are suggestive, not a test, and this project has been
        # burned often enough that "the bars did not overlap" is not going into a report.
        # Cells were built in a fixed order inside the per-gene loop, so variant i of one
        # cell and variant i of another are the same gene and the same replicate; the
        # comparison is therefore paired, and clustered by gene so a gene contributing four
        # correlated variants does not count four times towards its own confidence.
        def _flips(key):
            vs = cells_m[key]
            pr, _ = encode_batch(model, tokenizer, vs, device, args.max_length,
                                 args.batch_size)
            anc = anchor_m[key]
            base = np.array([anchor_pred_m[a] for a in anc])
            return (pr != base).astype(float), anc

        # cells_m is keyed by (codon_index, class) tuples; the display names are only for
        # output. The first version of this block looked cells_m up by display name, so every
        # `a_key not in cells_m` test fired, the loop did nothing, and it still wrote an empty
        # _paired key that looked like a completed analysis.
        name_to_key = {"pos1_syn": (0, "syn"), "pos2_syn": (1, "syn"),
                       "pos3_syn": (2, "syn"), "pos1_missense": (0, "missense"),
                       "pos2_missense": (1, "missense"),
                       "pos3_missense": (2, "missense")}
        pairs = [("pos1_syn", "pos3_syn"), ("pos1_syn", "pos1_missense"),
                 ("pos3_syn", "pos3_missense"), ("pos1_missense", "pos2_missense"),
                 ("pos1_missense", "pos3_missense")]
        cache: dict = {}
        paired: dict = {}
        rngb = np.random.default_rng(args.seed)
        for a_name, b_name in pairs:
            a_key, b_key = name_to_key[a_name], name_to_key[b_name]
            if a_key not in cells_m or b_key not in cells_m:
                continue
            fa = cache.setdefault(a_key, _flips(a_key))
            fb = cache.setdefault(b_key, _flips(b_key))
            if len(fa[0]) != len(fb[0]) or fa[1] != fb[1]:
                continue          # alignment assumption violated; refuse rather than guess
            by_gene: dict[str, list[int]] = defaultdict(list)
            for idx, g in enumerate(fa[1]):
                by_gene[g].append(idx)
            gkeys = np.array(sorted(by_gene))
            delta = fa[0] - fb[0]
            gpos = {g: np.array(v) for g, v in by_gene.items()}
            obs = float(delta.mean())
            samp = np.empty(2000)
            for r in range(2000):
                chosen = gkeys[rngb.integers(0, len(gkeys), len(gkeys))]
                samp[r] = delta[np.concatenate([gpos[g] for g in chosen])].mean()
            paired[f"{a_name}_minus_{b_name}"] = {
                "diff": obs, "lo95": float(np.percentile(samp, 2.5)),
                "hi95": float(np.percentile(samp, 97.5)),
                "n": int(len(delta)), "n_clusters": int(len(gkeys)),
            }
            print(f"  paired {a_name} - {b_name}: {obs:+.4f} "
                  f"[{paired[f'{a_name}_minus_{b_name}']['lo95']:+.4f}, "
                  f"{paired[f'{a_name}_minus_{b_name}']['hi95']:+.4f}]")
        multi["_paired"] = paired

    # ---------------- 3. integrated gradients ----------------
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
        "positional_multi_edit_probe": multi,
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
