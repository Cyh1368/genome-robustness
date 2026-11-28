#!/usr/bin/env python3
"""Measure the robustness of a fine-tuned genome language model.

Implements the evaluation metrics from the project proposal on the frozen CARD
split:

  SFR   synonymous flip rate      fraction of protein-preserving recodings that
                                  change the prediction. Lower is better.
  CFR   control flip rate         the same count for random substitutions of
                                  exactly the same nucleotide count. This is the
                                  number SFR has to be read against: a
                                  synonymous recoding at p=0.3 changes a mean of
                                  ~98 nucleotides, so SFR on its own measures
                                  edit size as much as it measures fragility.
                                  The claim is the SFR - CFR gap, not SFR.
  DFR   destructive flip rate     flip rate under frameshift and nonsense edits,
                                  which destroy the protein. Higher is better.
  ESR   embedding shift rate      E||h(x-)-h(x)|| / E||h(x+)-h(x)||. A model that
                                  has simply collapsed its representations gets a
                                  perfect SFR and an ESR near 1, so report it
                                  next to macro-F1 rather than by itself.

plus macro-F1 on the unedited sequences.

Edits are only defined on valid coding sequences, so the flip-rate denominators
are the valid-CDS rows; macro-F1 is also reported on the whole split so it is
comparable with the training job's own number.

Confidence intervals cluster on CARD ARO terms (and, for controls, the source
genome), because alleles of one family are not independent observations -- the
same reasoning the split itself uses. That needs the sidecar written by
build_split_metadata.py; without it the CIs fall back to clustering by row.

Usage:
    python scripts/eval_robustness.py \
        --model-path outputs/card_amr_binary_dnabert2 \
        --data-dir data/frozen/card_amr_binary_v1 \
        --out results/robustness_dnabert2_card_test.json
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
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from variants import (  # noqa: E402
    frameshift,
    is_valid_cds,
    missense_recode,
    nonsense,
    n_substitutions,
    random_substitute,
    synonymous_recode,
)


def load_rows(data_dir: Path, meta_dir: Path | None, split: str):
    with (data_dir / f"{split}.csv").open() as handle:
        rows = [(r["sequence"], int(r["label"])) for r in csv.DictReader(handle)]
    valid = [is_valid_cds(seq) for seq, _ in rows]
    groups: list[str | None] = [None] * len(rows)
    meta_path = Path(meta_dir or data_dir) / f"{split}.meta.csv"
    if meta_path.is_file():
        with meta_path.open() as handle:
            for rec in csv.DictReader(handle):
                i = int(rec["row"])
                if i < len(rows):
                    groups[i] = rec["group"]
    else:
        print(f"note: no {meta_path.name}; CIs will cluster by row, not by ARO family",
              file=sys.stderr)
        groups = [f"row{i}" for i in range(len(rows))]
    return rows, groups, valid


def generate_variants(rows, valid, p_values, k, seed):
    """{(row, condition, p): [variant sequences]}; p is 0.0 for destructive edits.

    Returns edit sizes keyed by (condition, p), NOT by p alone. The first version
    keyed them by p and populated them only from the synonymous variant, so the
    result JSON's `mean_edit_size_nt` read as a property of p shared by every
    condition. It was not: the missense condition was silently 2.08x larger, which is
    the confound INVALIDATION_missense_recode.md is about. Per-condition sizes plus
    the check in main() are what make that class of error visible.
    """
    out: dict[tuple[int, str, float], list[str]] = {}
    edit_sizes: dict[tuple[str, float], list[int]] = defaultdict(list)
    for i, (seq, _) in enumerate(rows):
        if not valid[i]:
            continue
        for p in p_values:
            syns, ctrls, miss = [], [], []
            for j in range(k):
                key = f"{seed}:{i}:{p}:{j}"
                # Same seed -> synonymous_recode and missense_recode pick the
                # same codon positions; passing the synonymous variant as the
                # reference additionally forces the same per-codon Hamming distance,
                # so the two change an identical number of nucleotides and differ
                # ONLY in whether the amino acid changes.
                recoded = synonymous_recode(seq, p, random.Random(key))
                syns.append(recoded)
                miss.append(missense_recode(seq, p, random.Random(key),
                                            reference=recoded))
                # Same number of nucleotide changes, protein not preserved.
                ctrls.append(random_substitute(seq, n_substitutions(seq, recoded),
                                               random.Random(key)))
                edit_sizes[("syn", p)].append(n_substitutions(seq, recoded))
                edit_sizes[("miss", p)].append(n_substitutions(seq, miss[-1]))
                edit_sizes[("ctrl", p)].append(n_substitutions(seq, ctrls[-1]))
            out[(i, "syn", p)] = syns
            out[(i, "ctrl", p)] = ctrls
            out[(i, "miss", p)] = miss
        out[(i, "frameshift", 0.0)] = [
            frameshift(seq, random.Random(f"{seed}:{i}:fs:{j}")) for j in range(k)]
        out[(i, "nonsense", 0.0)] = [
            nonsense(seq, random.Random(f"{seed}:{i}:ns:{j}")) for j in range(k)]
    return out, {(c, pv): float(np.mean(v)) if v else 0.0
                 for (c, pv), v in edit_sizes.items()}


def last_layer(hidden_states):
    """The (B, L, H) last-layer tensor, whatever the model returns.

    DNABERT-2's custom modelling code returns a single (B, L, H) tensor in
    `output.hidden_states`, NOT the tuple of per-layer states that HuggingFace's
    own BERT returns. Writing the obvious `hidden_states[-1]` therefore selects
    the last *sequence in the batch* rather than the last *layer*, and it does so
    silently because the result is still a well-shaped float tensor. Every pooled
    embedding then came from one arbitrary member of the batch and changed when
    batch composition changed -- a ~4.0 displacement on embeddings of norm ~4.4,
    which is most of the vector. Measured and confirmed before this fix: the same
    sequence embedded to vectors 3.9 apart depending on its padding partner.

    Logits were never affected, so all flip rates and macro-F1 stand; only the
    embedding-shift metric was wrong. Pooled embeddings from before this fix are
    not comparable to those after it.
    """
    return hidden_states[-1] if isinstance(hidden_states, (tuple, list)) \
        else hidden_states


@torch.no_grad()
def encode(model, tokenizer, texts, batch_size, device, max_length):
    """Predicted class and attention-masked mean-pooled last-layer embeddings.

    Runs under autocast with fp32 weights, matching how the model was trained
    (--fp16 is AMP, not a fp16 model). Loading the weights as fp16 instead
    breaks DNABERT-2's custom attention: its RoPE path builds fp32 tensors, so
    the fallback matmul dies with "expected scalar type Half but found Float".
    """
    preds, embeds = [], []
    amp = device == "cuda"
    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        enc = tokenizer(batch, return_tensors="pt", padding="longest",
                        max_length=max_length, truncation=True)
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=amp):
            out = model(**enc, output_hidden_states=True)
        preds.append(out.logits.argmax(-1).cpu().numpy())
        hidden = last_layer(out.hidden_states)                            # (B, L, H)
        mask = enc["attention_mask"].unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
        embeds.append(pooled.float().cpu().numpy())
    if not preds:
        return np.array([], dtype=int), np.zeros((0, 1), dtype=np.float32)
    return np.concatenate(preds), np.vstack(embeds)


def cluster_bootstrap(rowvals: dict[str, dict[int, float]], groups, valid_idx, reps, seed=0):
    """2.5/97.5 percentiles per metric, resampling ARO families with replacement."""
    by_group: dict[str, list[int]] = defaultdict(list)
    for i in valid_idx:
        by_group[groups[i]].append(i)
    rng = np.random.default_rng(seed)
    keys = np.array(sorted(by_group))
    n = len(keys)

    samples: dict[str, list[float]] = defaultdict(list)
    for _ in range(reps):
        chosen = keys[rng.integers(0, n, n)]
        idx = [i for key in chosen for i in by_group[key]]
        for metric, table in rowvals.items():
            vals = [table[i] for i in idx if i in table and np.isfinite(table[i])]
            if vals:
                samples[metric].append(float(np.mean(vals)))
    return {m: {"lo95": float(np.percentile(v, 2.5)), "hi95": float(np.percentile(v, 97.5))}
            for m, v in samples.items() if len(v) >= 10}


def warn_on_edit_size_mismatch(mean_edit, p_values, tol: float = 0.05):
    """Warn when two conditions being compared change different numbers of nucleotides.

    Flip rates are only comparable across conditions when the conditions change
    comparable numbers of nucleotides. The missense control was silently 2.08x larger
    than the synonymous one, and the resulting MFR - SFR of +0.049 was published as
    genetic-code sensitivity; see INVALIDATION_missense_recode.md. Warns rather than
    aborting so a deliberate size-unmatched comparison stays possible, but never lets
    one pass silently.

    Returns the list of warning strings so tests can assert on the real code path
    rather than on a reimplementation of it -- the failure mode that let the original
    bug through a test whose heading claimed the property it did not check.
    """
    found = []
    for p in p_values:
        syn_size = mean_edit.get(("syn", p), float("nan"))
        for cond in ("miss", "ctrl"):
            size = mean_edit.get((cond, p), float("nan"))
            if not syn_size or not (size == size):
                continue
            ratio = size / syn_size
            if abs(ratio - 1.0) > tol:
                found.append(
                    f"WARNING: at p={p:g}, condition '{cond}' changes {size:.1f} "
                    f"nucleotides vs synonymous {syn_size:.1f} (ratio {ratio:.3f}). "
                    f"Flip rates for these two conditions are NOT size-matched and "
                    f"their difference is not interpretable as biology.")
    for w in found:
        print(w, flush=True)
    return found


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--meta-dir", default=None)
    ap.add_argument("--split", default="test")
    ap.add_argument("--p-values", type=float, nargs="+", default=[0.05, 0.10, 0.30])
    ap.add_argument("--variants-per-seq", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--max-rows", type=int, default=None, help="cap rows, for a smoke test")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True,
                                              use_fast=True, model_max_length=args.max_length)
    # fp32 weights + autocast, not a fp16 model; see encode().
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_path, trust_remote_code=True).to(device)
    model.eval()

    rows, groups, valid = load_rows(Path(args.data_dir),
                                    Path(args.meta_dir) if args.meta_dir else None,
                                    args.split)
    if args.max_rows:
        rows, groups, valid = rows[:args.max_rows], groups[:args.max_rows], valid[:args.max_rows]
    labels = np.array([y for _, y in rows])
    valid_idx = [i for i in range(len(rows)) if valid[i]]
    print(f"{args.split}: {len(rows)} rows, {len(valid_idx)} valid CDS "
          f"({len(valid_idx) / len(rows):.1%})")

    variants, mean_edit = generate_variants(rows, valid, args.p_values,
                                            args.variants_per_seq, args.seed)

    warn_on_edit_size_mismatch(mean_edit, args.p_values)

    anchor_texts = [rows[i][0] for i in valid_idx]
    pos_of = {i: n for n, i in enumerate(valid_idx)}
    anchor_pred, anchor_emb = encode(model, tokenizer, anchor_texts,
                                     args.batch_size, device, args.max_length)

    # rowvals[metric][row] = that row's own rate; metrics are averaged over rows,
    # which keeps one gene contributing one observation regardless of how many
    # variants were drawn for it.
    rowvals: dict[str, dict[int, float]] = defaultdict(dict)
    shift_syn: dict[int, list[float]] = defaultdict(list)
    shift_dest: dict[int, list[float]] = defaultdict(list)
    shift_miss: dict[int, list[float]] = defaultdict(list)
    p_max = max(args.p_values)

    for n, i in enumerate(valid_idx):
        a_emb = anchor_emb[n]
        for p in args.p_values:
            s_pred, s_emb = encode(model, tokenizer, variants[(i, "syn", p)],
                                   args.batch_size, device, args.max_length)
            c_pred, _ = encode(model, tokenizer, variants[(i, "ctrl", p)],
                               args.batch_size, device, args.max_length)
            m_pred, m_emb = encode(model, tokenizer, variants[(i, "miss", p)],
                                   args.batch_size, device, args.max_length)
            rowvals[f"sfr_p{p:g}"][i] = float(np.mean(s_pred != anchor_pred[n]))
            rowvals[f"cfr_p{p:g}"][i] = float(np.mean(c_pred != anchor_pred[n]))
            rowvals[f"mfr_p{p:g}"][i] = float(np.mean(m_pred != anchor_pred[n]))
            if abs(p - p_max) < 1e-9:
                shift_syn[i].append(float(np.linalg.norm(s_emb - a_emb, axis=1).mean()))
                shift_miss[i].append(float(np.linalg.norm(m_emb - a_emb, axis=1).mean()))
        for cond, bucket in (("frameshift", "dfr_frameshift"), ("nonsense", "dfr_nonsense")):
            v_pred, v_emb = encode(model, tokenizer, variants[(i, cond, 0.0)],
                                   args.batch_size, device, args.max_length)
            rowvals[bucket][i] = float(np.mean(v_pred != anchor_pred[n]))
            shift_dest[i].append(float(np.linalg.norm(v_emb - a_emb, axis=1).mean()))
        rowvals["dfr_combined"][i] = float(np.mean([rowvals["dfr_frameshift"][i],
                                                    rowvals["dfr_nonsense"][i]]))
        rowvals["shift_synonymous"][i] = float(np.mean(shift_syn[i])) if shift_syn[i] else np.nan
        rowvals["shift_destructive"][i] = float(np.mean(shift_dest[i])) if shift_dest[i] else np.nan
        rowvals["shift_missense"][i] = float(np.mean(shift_miss[i])) if shift_miss[i] else np.nan
        # Paired per-row differences. cluster_bootstrap resamples ARO families and
        # averages whatever columns exist, so expressing the difference as its own
        # per-row column gives it a properly PAIRED interval for free -- the same
        # gene, seed, codon positions and nucleotide budget on both sides.
        #
        # This matters more than it looks. The retracted +0.049 MFR-SFR and the
        # corrected -0.016 are both point estimates; without a paired interval neither
        # can be called a finding, and separate CIs on MFR and SFR cannot settle a
        # difference between them. Note also that ESR is a ratio of means, so the
        # paired companion reported here is the difference of shifts, not a ratio.
        for p_ in args.p_values:
            rowvals[f"mfr_minus_sfr_p{p_:g}"][i] = (
                rowvals[f"mfr_p{p_:g}"][i] - rowvals[f"sfr_p{p_:g}"][i])
            rowvals[f"sfr_minus_cfr_p{p_:g}"][i] = (
                rowvals[f"sfr_p{p_:g}"][i] - rowvals[f"cfr_p{p_:g}"][i])
        if np.isfinite(rowvals["shift_missense"][i]) and np.isfinite(rowvals["shift_synonymous"][i]):
            rowvals["shift_missense_minus_syn"][i] = (
                rowvals["shift_missense"][i] - rowvals["shift_synonymous"][i])
        print(f"  encoded variants for row {n + 1}/{len(valid_idx)}", end="\r", flush=True)
    print()

    def mean(metric, subset=None):
        idx = valid_idx if subset is None else subset
        vals = [rowvals[metric][i] for i in idx if i in rowvals[metric]
                and np.isfinite(rowvals[metric][i])]
        return float(np.mean(vals)) if vals else float("nan")

    unedited_pred, _ = encode(model, tokenizer, [s for s, _ in rows],
                              args.batch_size, device, args.max_length)

    syn_norm = mean("shift_synonymous")
    dest_norm = mean("shift_destructive")

    result = {
        "model_path": str(args.model_path),
        "data_dir": str(args.data_dir),
        "split": args.split,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": args.seed,
        "variants_per_seq": args.variants_per_seq,
        "max_length": args.max_length,
        "n_rows": len(rows),
        "n_valid_cds": len(valid_idx),
        # Per condition, not per p. See generate_variants' docstring.
        "mean_edit_size_nt": {
            f"{c}@p{p:g}": mean_edit.get((c, p), float("nan"))
            for p in args.p_values
            for c in ("syn", "miss", "ctrl")},
        "macro_f1_all_rows": float(f1_score(labels, unedited_pred, average="macro")),
        "macro_f1_valid_cds": float(f1_score(labels[valid_idx], anchor_pred, average="macro")),
        "accuracy_all_rows": float(np.mean(unedited_pred == labels)),
        "sfr": {f"p{p:g}": mean(f"sfr_p{p:g}") for p in args.p_values},
        "control_flip_rate": {f"p{p:g}": mean(f"cfr_p{p:g}") for p in args.p_values},
        "missense_flip_rate": {f"p{p:g}": mean(f"mfr_p{p:g}") for p in args.p_values},
        "sfr_minus_cfr": {f"p{p:g}": mean(f"sfr_p{p:g}") - mean(f"cfr_p{p:g}")
                          for p in args.p_values},
        # The interpretable contrast: same codon positions, same edit size, the
        # only difference being whether the amino acid changes.
        "missense_minus_synonymous": {f"p{p:g}": mean(f"mfr_p{p:g}") - mean(f"sfr_p{p:g}")
                                      for p in args.p_values},
        "dfr_frameshift": mean("dfr_frameshift"),
        "dfr_nonsense": mean("dfr_nonsense"),
        "dfr_combined": mean("dfr_combined"),
        "embedding_shift": {
            "synonymous": syn_norm,
            "destructive": dest_norm,
            "missense": mean("shift_missense"),
            "ratio_destructive_over_synonymous": (dest_norm / syn_norm if syn_norm
                                                  else float("nan")),
            "ratio_missense_over_synonymous": (mean("shift_missense") / syn_norm
                                               if syn_norm else float("nan")),
        },
        # Paired point estimates to sit next to their intervals in bootstrap95.
        "paired_differences": {
            **{f"mfr_minus_sfr_p{p:g}": mean(f"mfr_minus_sfr_p{p:g}")
               for p in args.p_values},
            **{f"sfr_minus_cfr_p{p:g}": mean(f"sfr_minus_cfr_p{p:g}")
               for p in args.p_values},
            "shift_missense_minus_synonymous": mean("shift_missense_minus_syn"),
        },
        "by_label": {},
    }

    for lab in sorted(set(labels.tolist())):
        sub = [i for i in valid_idx if labels[i] == lab]
        result["by_label"][str(lab)] = {
            "n_valid": len(sub),
            "sfr": {f"p{p:g}": mean(f"sfr_p{p:g}", sub) for p in args.p_values},
            "control_flip_rate": {f"p{p:g}": mean(f"cfr_p{p:g}", sub) for p in args.p_values},
            "missense_flip_rate": {f"p{p:g}": mean(f"mfr_p{p:g}", sub) for p in args.p_values},
            "dfr_combined": mean("dfr_combined", sub),
        }

    if args.bootstrap:
        print(f"cluster bootstrap ({args.bootstrap} resamples, clustered on ARO term / genome)…")
        result["bootstrap95"] = cluster_bootstrap(rowvals, groups, valid_idx,
                                                  args.bootstrap, args.seed)

    # Per-row values, so two models evaluated on this split can be compared
    # PAIRWISE. Variants are seeded from (seed, row index, p) and not from the
    # model, so every arm sees bit-identical recodings of bit-identical genes; the
    # two runs are therefore paired observations, not independent samples. That
    # matters a lot here: with per-arm CIs the baseline and contrastive SFR
    # intervals overlap slightly and the honest summary would have to be
    # "inconclusive", while the paired difference is far better determined because
    # the dominant variance term -- which genes are hard -- cancels.
    # NaN becomes null; json has no NaN literal.
    result["per_row"] = {
        metric: {str(i): (None if not np.isfinite(v) else float(v))
                 for i, v in sorted(table.items())}
        for metric, table in rowvals.items()
    }
    result["per_row_groups"] = {str(i): groups[i] for i in valid_idx}

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")

    print(json.dumps({k: v for k, v in result.items()
                      if k not in ("by_label", "bootstrap95")}, indent=2))
    print("\nby label:")
    print(json.dumps(result["by_label"], indent=2))
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
