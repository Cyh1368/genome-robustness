#!/usr/bin/env python3
"""M12 -- case study: genes where ONE synonymous edit flips the baseline.

The proposal asks to "examine genes where a single synonymous substitution flips the
baseline prediction but not our model's, and inspect the edited codon".

M4's flip-distance JSON records that a gene flipped at distance 1 but not WHICH edit did
it -- the greedy search reports the distance, not the winning substitution. So this script
re-searches just those genes exhaustively: every eligible single synonymous substitution
is tried, and the ones that actually flip the prediction are characterised.

What gets recorded per flipping edit, and why each one is there:

  codon_position   1/2/3 -- ties directly to M10's positional probe.
  rel_position     distance into the gene as a fraction. M4 found flips clustering at the
                   5' end; if single-edit flips are also 5'-weighted that is the same
                   boundary geometry, not a coincidence.
  transition       transition vs transversion. Synonymous third-position edits are
                   overwhelmingly transitions, so a transition-heavy result mostly means
                   "third positions", and must not be read as a methylation/CpG story.
  local_gc         GC in a +-30 nt window.
  amino_acid       which residue the codon encodes -- the recoding never changes it, so
                   this is the residue whose codon the model was sensitive to.

The comparison the proposal actually wants is the baseline/contrastive pair on the SAME
genes: genes that flip on one edit for the baseline and where the fine-tuned model does
NOT flip inside the search budget. Reporting only the baseline's fragile genes would
describe the problem, not the intervention.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from eval_robustness import load_rows
from variants import CODON_TABLE, codons, is_valid_cds

BASES = ("A", "C", "G", "T")
PURINES = set("AG")
WINDOW = 30


def is_transition(a: str, b: str) -> bool:
    """Purine<->purine or pyrimidine<->pyrimidine.

    The first version of this returned ``(a in PURINES) != (b in PURINES)``, which is
    True exactly when the change CROSSES the purine/pyrimidine boundary -- that is a
    transversion, the opposite of what the name says. A sanity check on A>G, A>C and C>T
    caught it. Worth recording because the function was otherwise well-formed, returned
    a plausible boolean, and fed a reported "fraction of flipping edits that are
    transitions" figure: an inverted predicate does not raise, it just reports the
    complement and looks like a finding.
    """
    return (a in PURINES) == (b in PURINES)


def synonymous_options(seq: str) -> list[dict]:
    """Every single-nucleotide synonymous substitution, with its metadata."""
    cods = codons(seq)
    out = []
    for ci in range(1, len(cods) - 1):
        cur = cods[ci]
        aa = CODON_TABLE[cur]
        for q in range(3):
            for b in BASES:
                if b == cur[q]:
                    continue
                mut = cur[:q] + b + cur[q + 1:]
                if CODON_TABLE[mut] != aa:
                    continue          # keep only truly synonymous single-nt edits
                lo, hi = max(0, ci * 3 - WINDOW), min(len(seq), ci * 3 + 3 + WINDOW)
                win = seq[lo:hi]
                out.append({
                    "codon_index": ci,
                    "codon_position": q + 1,
                    "from_codon": cur,
                    "to_codon": mut,
                    "from_nt": cur[q],
                    "to_nt": b,
                    "amino_acid": aa,
                    "transition": is_transition(cur[q], b),
                    "rel_position": ci / max(1, len(cods) - 2),
                    "local_gc": (win.count("G") + win.count("C")) / max(1, len(win)),
                })
    return out


def predict(model, tokenizer, seqs, device, max_length, batch_size):
    preds = []
    with torch.no_grad():
        for i in range(0, len(seqs), batch_size):
            chunk = seqs[i:i + batch_size]
            enc = tokenizer(chunk, return_tensors="pt", padding=True, truncation=True,
                            max_length=max_length).to(device)
            preds.append(model(**enc).logits.float().argmax(-1).cpu().numpy())
    return np.concatenate(preds)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", default=[],
                    help="label=path; the first is treated as the baseline")
    ap.add_argument("--flip-json", action="append", default=[],
                    help="label=path of a flip_distance JSON, matched to --model")
    ap.add_argument("--data-dir", default="data/frozen/card_amr_binary_v1")
    ap.add_argument("--split", default="test")
    ap.add_argument("--max-genes", type=int, default=60)
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--out", default="results/case_study_single_edit.json")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows, _groups, valid = load_rows(Path(args.data_dir), None, args.split)

    flip = {}
    for spec in args.flip_json:
        label, path = spec.split("=", 1)
        flip[label] = json.loads(Path(path).read_text())

    labels = [s.split("=", 1)[0] for s in args.model]
    if not labels:
        raise SystemExit("no --model given")
    base_label = labels[0]
    if base_label not in flip:
        raise SystemExit(f"no flip JSON for baseline arm '{base_label}'")

    # Genes the baseline flips on a single synonymous edit.
    at_one = {int(e["row"]) for e in flip[base_label]["per_sequence"]
              if e["distance"] == 1 and not e["censored"]}
    print(f"baseline flips on ONE synonymous edit: {len(at_one)} genes")

    # Genes where each other arm does NOT flip inside its budget -- the intervention
    # working on exactly the genes the baseline could not defend.
    rescued: dict[str, set] = {}
    for label in labels[1:]:
        if label not in flip:
            continue
        never = {int(e["row"]) for e in flip[label]["per_sequence"] if e["censored"]}
        rescued[label] = at_one & never
        print(f"  {label}: of those {len(at_one)}, {len(rescued[label])} do not flip "
              f"within budget")

    targets = sorted(at_one)[: args.max_genes]
    print(f"characterising edits for {len(targets)} genes")

    per_model: dict[str, dict] = {}
    for spec in args.model:
        label, path = spec.split("=", 1)
        tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
        model = AutoModelForSequenceClassification.from_pretrained(
            path, trust_remote_code=True).to(device).eval()

        flipping: list[dict] = []
        background: list[dict] = []
        n_options_total = 0
        genes_with_flip = 0
        for row in targets:
            seq = rows[row][0]
            if not is_valid_cds(seq):
                continue
            base_pred = predict(model, tok, [seq], device, args.max_length,
                                args.batch_size)[0]
            opts = synonymous_options(seq)
            n_options_total += len(opts)
            # Background profile: the shape of ALL eligible synonymous single-nucleotide
            # edits over the same genes. Without it, "60% of flipping edits sit at codon
            # position 3" is uninterpretable, because the overwhelming majority of
            # eligible synonymous edits sit at position 3 in the first place. The flipping
            # subset is only interesting where it DEPARTS from this.
            background.extend(dict(o, row=row) for o in opts)
            variants = []
            for o in opts:
                c = codons(seq)
                c[o["codon_index"]] = o["to_codon"]
                variants.append("".join(c))
            if not variants:
                continue
            preds = predict(model, tok, variants, device, args.max_length,
                            args.batch_size)
            hits = [dict(o, row=row) for o, pv in zip(opts, preds)
                    if pv != base_pred]
            if hits:
                genes_with_flip += 1
                flipping.extend(hits)

        def profile(edits: list[dict]) -> dict:
            if not edits:
                return {"n": 0}
            pos = Counter(e["codon_position"] for e in edits)
            rel = np.array([e["rel_position"] for e in edits])
            return {
                "n": len(edits),
                "by_codon_position": {str(k): pos.get(k, 0) for k in (1, 2, 3)},
                "frac_codon_position_3": pos.get(3, 0) / len(edits),
                "frac_transitions": sum(e["transition"] for e in edits) / len(edits),
                "mean_rel_position": float(rel.mean()),
                "frac_in_first_quartile_of_gene": float(np.mean(rel < 0.25)),
                "mean_local_gc": float(np.mean([e["local_gc"] for e in edits])),
            }

        bg = profile(background)
        fl = profile(flipping)
        pos_hist = Counter(h["codon_position"] for h in flipping)
        per_model[label] = {
            "genes_examined": len(targets),
            "genes_with_at_least_one_single_synonymous_flip": genes_with_flip,
            "single_synonymous_options_examined": n_options_total,
            "flipping_edits_found": len(flipping),
            "flips_per_gene_mean": len(flipping) / max(1, genes_with_flip),
            # Background = every eligible edit; flipping = the subset that changed the
            # prediction. The comparison between these two columns IS the finding.
            "background_profile": bg,
            "flipping_profile": fl,
            "enrichment": {
                "codon_position_3": (fl.get("frac_codon_position_3", float("nan")) /
                                     bg.get("frac_codon_position_3", float("nan"))),
                "transitions": (fl.get("frac_transitions", float("nan")) /
                                bg.get("frac_transitions", float("nan"))),
                "first_quartile": (fl.get("frac_in_first_quartile_of_gene",
                                          float("nan")) /
                                   bg.get("frac_in_first_quartile_of_gene",
                                          float("nan"))),
            },
            "by_codon_position": {str(k): pos_hist.get(k, 0) for k in (1, 2, 3)},
            "frac_codon_position_3": pos_hist.get(3, 0) / max(1, len(flipping)),
            "frac_transitions": sum(h["transition"] for h in flipping) / max(1, len(flipping)),
            "mean_rel_position": fl.get("mean_rel_position"),
            "frac_in_first_quartile_of_gene": fl.get("frac_in_first_quartile_of_gene"),
            "mean_local_gc": fl.get("mean_local_gc"),
            "top_amino_acids": Counter(h["amino_acid"] for h in flipping).most_common(8),
            "top_codon_changes": Counter(f"{h['from_codon']}>{h['to_codon']}"
                                         for h in flipping).most_common(10),
            "edits": flipping[:400],
        }
        m = per_model[label]
        e = m["enrichment"]
        print(f"  {label}: {m['flipping_edits_found']} flipping edits over "
              f"{m['genes_with_at_least_one_single_synonymous_flip']} genes; "
              f"enrichment vs background: pos3 x{e['codon_position_3']:.2f}, "
              f"transitions x{e['transitions']:.2f}, "
              f"5'-quartile x{e['first_quartile']:.2f}")
        del model
        if device == "cuda":
            torch.cuda.empty_cache()

    out = {
        "models": args.model, "split": args.split,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "baseline_label": base_label,
        "baseline_single_edit_flip_genes": len(at_one),
        "rescued_by_arm": {k: sorted(v) for k, v in rescued.items()},
        "rescued_counts": {k: len(v) for k, v in rescued.items()},
        "per_model": per_model,
        "interpretation_guard": (
            "Synonymous single-nucleotide edits are overwhelmingly transitions at codon "
            "position 3, because that is what the genetic code permits. A transition- or "
            "position-3-heavy profile among flipping edits therefore says the fragile "
            "edits are the COMMON ones, not that the model has a specific mechanism. "
            "background_profile and enrichment are computed for exactly this reason: read "
            "the enrichment, not the raw flipping_profile fraction."),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
