#!/usr/bin/env python3
"""M12 reporting -- the shape of the intervention on the baseline's most fragile genes.

CPU-only, reads committed JSON. The table it prints was produced by hand once and then
committed as a script, because a table in a report that no script can regenerate is not
evidence -- that is exactly how M6 came to quote a paired flip-distance CI that nothing
could reproduce.

  python scripts/report_case_study.py \
      --case-study results/case_study_single_edit.json \
      --flip baseline=results/flip_distance_dnabert2_card_test.json \
      --flip contrastive=results/flip_distance_contrastive_fixed.json \
      --flip hard=results/flip_distance_hard_fixed.json
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def bucket(e: dict, lo_split: int = 3, hi_split: int = 8) -> str:
    if e["censored"]:
        return ">budget"
    d = e["distance"]
    if d == 1:
        return "d=1"
    if d == 2:
        return "d=2"
    if d <= lo_split:
        return "d=3"
    if d <= hi_split:
        return "d=4-8"
    return "d=9-budget"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case-study", default="results/case_study_single_edit.json")
    ap.add_argument("--flip", action="append", default=[], help="LABEL=path")
    ap.add_argument("--out", default="results/case_study_table.json")
    args = ap.parse_args()

    cs = json.loads(Path(args.case_study).read_text())
    docs: dict[str, dict] = {}
    for spec in args.flip:
        label, path = spec.split("=", 1)
        docs[label] = json.loads(Path(path).read_text())
    if not docs:
        raise SystemExit("need at least one --flip LABEL=PATH")

    base_label = cs["baseline_label"]
    if base_label not in docs:
        raise SystemExit(f"baseline label {base_label!r} not among --flip labels")
    at_one = {int(e["row"]) for e in docs[base_label]["per_sequence"]
              if e["distance"] == 1 and not e["censored"]}
    budget = docs[base_label]["budget"]

    print(f"{len(at_one)} genes flip the {base_label} prediction on a SINGLE synonymous "
          f"edit (search budget {budget}).")
    print("Their flip distance under each model:\n")
    cols = ["d=1", "d=2", "d=3", "d=4-8", "d=9-budget", ">budget"]
    print(f"  {'model':<14}" + "".join(f"{c:>12}" for c in cols))
    table: dict[str, dict] = {}
    for label, doc in docs.items():
        m = {int(e["row"]): e for e in doc["per_sequence"]}
        c = Counter(bucket(m[r]) for r in at_one if r in m)
        table[label] = dict(c)
        print(f"  {label:<14}" + "".join(f"{c.get(k, 0):>12}" for k in cols))

    print("\nThe shape is the finding, not any single cell: the intervention does not "
          "defend\nthese genes outright, it moves them rightward along the edit-distance "
          "axis. A model\nthat had learned the genetic code would move them past the "
          "budget, so '>budget' is the\ncolumn the proposal's hypothesis would grow, and "
          "it is the one to watch rather than\nd=1 shrinking.")

    # Per-model enrichment from the exhaustive enumeration, with the sample size that
    # actually backs it. The flipping-edit count, not the gene count, is what these
    # fractions are computed over -- and for a model where one gene contributes most of
    # the flips, they describe one gene.
    print("\nEnrichment of flipping edits over the background of all eligible single "
          "synonymous edits:")
    print(f"  {'model':<14}{'n flips':>9}{'n genes':>8}   "
          f"{'pos3':>8}{'transition':>12}{'5prime':>8}{'GC':>8}")
    for label, m in cs["per_model"].items():
        fl, bg, en = m["flipping_profile"], m["background_profile"], m["enrichment"]
        print(f"  {label:<14}{fl['n']:>9}{m['genes_with_at_least_one_single_synonymous_flip']:>8}"
              f"{'x'+format(en['codon_position_3'], '.2f'):>8}"
              f"{'x'+format(en['transitions'], '.2f'):>12}"
              f"{'x'+format(en['first_quartile'], '.2f'):>8}"
              f"{format(fl['mean_local_gc'] - bg['mean_local_gc'], '+.3f'):>8}")
    print("\n  GC column is an absolute difference in mean local GC, not a ratio.")
    print("  Read the 'n genes' column before believing any enrichment: a model whose")
    print("  flips come from one gene is reporting that gene's sequence composition.")

    out = {"n_baseline_single_edit_genes": len(at_one), "budget": budget,
           "flip_distance_distribution": table,
           "enrichment": {k: v["enrichment"] for k, v in cs["per_model"].items()},
           "flips_per_model": {k: v["flipping_profile"]["n"]
                               for k, v in cs["per_model"].items()},
           "genes_with_flips_per_model": {
               k: v["genes_with_at_least_one_single_synonymous_flip"]
               for k, v in cs["per_model"].items()}}
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
