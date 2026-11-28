#!/usr/bin/env python3
"""Print a robustness-results comparison table from one or more eval_robustness JSONs.

Exists because the missense_recode invalidation (INVALIDATION_missense_recode.md)
requires comparing corrected runs against retracted ones, and because every milestone
report needs the same table. Hand-transcribing numbers into markdown is how the
retracted +0.049 MFR-SFR kept being repeated after it was known to be wrong.

  python scripts/report_robustness.py \
      "old=results/robustness_dnabert2_card_test.json" \
      "fixed=results/robustness_baseline_fixed_test.json" --p 0.3

Edit sizes are printed alongside every flip rate on purpose. The original harness
reported one edit size per p, taken from the synonymous condition only, which is what
let a 2.08x mismatch between the positive and its destructive control go unnoticed.
"""
from __future__ import annotations

import argparse
import json


def _esr(d: dict) -> tuple[float, float]:
    es = d.get("embedding_shift", {})
    return (es.get("ratio_missense_over_synonymous", float("nan")),
            es.get("ratio_destructive_over_synonymous", float("nan")))


def _size(d: dict, cond: str, p: str) -> float:
    return d.get("mean_edit_size_nt", {}).get(f"{cond}@{p}", float("nan"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="label=path.json")
    ap.add_argument("--p", default="0.3", help="p value for the headline row")
    ap.add_argument("--dose", action="store_true",
                    help="also print every p available in each run")
    args = ap.parse_args()

    p = f"p{args.p}"
    runs = [(s.split("=", 1)[0], json.load(open(s.split("=", 1)[1])))
            for s in args.runs]

    hdr = f"{'metric':<30}" + "".join(f"{lbl:>22}" for lbl, _ in runs)
    print(hdr)
    print("-" * len(hdr))

    def row(label: str, vals: list[float], digits: int = 4) -> None:
        print(f"{label:<30}" + "".join(
            (f"{v:>22.{digits}f}" if v == v else f"{'-':>22}") for v in vals))

    row("macro-F1 (valid CDS)", [d.get("macro_f1_valid_cds", float("nan"))
                                 for _, d in runs])
    row(f"SFR @{p}", [d["sfr"].get(p, float("nan")) for _, d in runs])
    row(f"CFR @{p}", [d["control_flip_rate"].get(p, float("nan")) for _, d in runs])
    row(f"MFR @{p}", [d["missense_flip_rate"].get(p, float("nan")) for _, d in runs])
    row(f"MFR - SFR @{p}", [d["missense_minus_synonymous"].get(p, float("nan"))
                            for _, d in runs])
    row(f"SFR - CFR @{p}", [d["sfr_minus_cfr"].get(p, float("nan")) for _, d in runs])
    row("DFR frameshift", [d.get("dfr_frameshift", float("nan")) for _, d in runs])
    row("DFR nonsense", [d.get("dfr_nonsense", float("nan")) for _, d in runs])
    mis, des = zip(*(_esr(d) for _, d in runs)) if runs else ((), ())
    row("ESR missense/syn", list(mis))
    row("ESR destructive/syn", list(des))

    print(f"\nmean nucleotides changed @{p}  "
          "(a flip-rate difference between conditions is only interpretable "
          "if these agree)")
    for cond, name in (("syn", "synonymous"), ("miss", "missense"), ("ctrl", "control")):
        vals = [_size(d, cond, p) for _, d in runs]
        if all(v != v for v in vals):
            continue          # pre-fix JSONs have no per-condition sizes
        print(f"  {name:<14}" + "".join(f"{v:>22.2f}" for v in vals))
    for lbl, d in runs:
        syn = _size(d, "syn", p)
        mis_s = _size(d, "miss", p)
        if syn == syn and mis_s == mis_s and syn:
            r = mis_s / syn
            flag = "OK" if abs(r - 1) <= 0.05 else "** NOT SIZE-MATCHED **"
            print(f"  {lbl}: missense/synonymous edit size = {r:.4f}  {flag}")

    if args.dose:
        print("\ndose response (SFR / MFR by p, with the synonymous nucleotide budget)")
        for lbl, d in runs:
            for k in d["sfr"]:
                print(f"  {lbl:<12} {k:<7} {d['mean_edit_size_nt'].get('syn@'+k, float('nan')):>7.1f}nt"
                      f"  SFR={d['sfr'][k]:.4f}  MFR={d['missense_flip_rate'].get(k, float('nan')):.4f}")


if __name__ == "__main__":
    main()
