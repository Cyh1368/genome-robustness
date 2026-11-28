#!/usr/bin/env python3
"""M8 -- aggregate the seed replicates into per-seed paired comparisons.

The proposal specifies three seeds. Everything published before M8 came from seed 42
(train.py's default, which the launch scripts used by omission). The corrected intervals
are what make this worth the GPU time: baseline MFR - SFR is -0.0161 with a 95% interval
of [-0.0454, +0.0276], so the interval does not exclude effects about as large as the one
originally claimed. "Not detected" was not "absent".

What this does, and the two ways it could have been done wrong:

* **Paired within each seed.** For each seed, the ARO-clustered paired bootstrap from
  scripts/compare_arms.py compares arm against baseline on the SAME genes and the SAME
  recodings, because eval_robustness derives every variant from (seed, row, p, j) and not
  from the model. The variant seed is held at 0 across replicates precisely so this stays
  true.

* **NOT pooled across seeds.** Pooling the rows of three seeds into one bootstrap would
  treat three independently trained models as three observations of one model, which
  throws away exactly the between-model variance the replicates exist to measure and
  produces a narrower interval than the data support. Each seed gets its own interval.

* **No between-seed interval either.** With three seeds a between-seed standard deviation
  has two degrees of freedom; the resulting interval is dominated by its own uncertainty
  and reporting one would imply a precision that does not exist. What n=3 CAN support is a
  replication count -- how many seeds independently put the effect in the predicted
  direction with an interval excluding zero -- plus the raw spread. Both are reported, and
  the missing interval is stated as missing rather than quietly substituted.
"""
from __future__ import annotations

import argparse
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path

from compare_arms import (DERIVED, METRICS, derived_series, flip_groups, flip_series,
                          paired_bootstrap, row_series)


def parse_spec(spec: str, n_parts: int) -> list[str]:
    parts = spec.split("=")
    if len(parts) != 2:
        raise SystemExit(f"bad spec {spec!r}: expected LABEL=PATH or LABEL:SEED=PATH")
    left, path = parts
    fields = left.split(":")
    if len(fields) != n_parts:
        raise SystemExit(f"bad spec {spec!r}: expected {n_parts} ':'-separated fields "
                         f"before '='")
    return fields + [path]


def load(path: str) -> dict:
    return json.loads(Path(path).read_text())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", action="append", default=[],
                    help="SEED=results/robustness_*.json")
    ap.add_argument("--arm", action="append", default=[],
                    help="LABEL:SEED=results/robustness_*.json")
    ap.add_argument("--baseline-flip", action="append", default=[],
                    help="SEED=results/flip_distance_*.json")
    ap.add_argument("--arm-flip", action="append", default=[],
                    help="LABEL:SEED=results/flip_distance_*.json")
    ap.add_argument("--reps", type=int, default=2000)
    ap.add_argument("--boot-seed", type=int, default=0)
    ap.add_argument("--out", default="results/seed_replicates.json")
    args = ap.parse_args()

    baselines: dict[int, dict] = {}
    for spec in args.baseline:
        seed, path = parse_spec(spec, 1)
        baselines[int(seed)] = load(path)
    arms: dict[str, dict[int, str]] = {}
    for spec in args.arm:
        label, seed, path = parse_spec(spec, 2)
        arms.setdefault(label, {})[int(seed)] = path

    base_flips: dict[int, dict] = {}
    for spec in args.baseline_flip:
        seed, path = parse_spec(spec, 1)
        base_flips[int(seed)] = load(path)
    arm_flips: dict[str, dict[int, str]] = {}
    for spec in args.arm_flip:
        label, seed, path = parse_spec(spec, 2)
        arm_flips.setdefault(label, {})[int(seed)] = path

    if not baselines or not arms:
        raise SystemExit("need at least one --baseline and one --arm")
    print(f"baseline seeds: {sorted(baselines)}")

    out: dict = {"baselines": {str(k): v.get("model_path") for k, v in baselines.items()},
                 "reps": args.reps, "arms": {}}

    for label, by_seed in arms.items():
        per_seed: dict[str, dict] = {}
        for seed in sorted(by_seed):
            b = baselines.get(seed)
            if b is None:
                print(f"  {label} seed {seed}: no baseline at this seed, skipped")
                continue
            arm = load(by_seed[seed])
            # {row_index: group_label}. Written first as
            # `{int(i): g for i, g in enumerate(b["per_row_groups"])}`, and enumerate over
            # a dict yields its KEYS, so g was the row-index string, not the ARO group. The
            # map became row -> its own index, every row its own cluster, and the bootstrap
            # silently degenerated to the row-wise one this project explicitly rejects:
            # 1863 clusters instead of 925, and a CI of [+0.061, +0.083] against the
            # published [+0.041, +0.110]. The POINT ESTIMATE was identical, which is what
            # makes it dangerous -- it reproduces the number you expect and only narrows
            # the interval. See test_aggregator_grouping in test_eval_metrics.py.
            groups = {int(k): v for k, v in b["per_row_groups"].items()}
            res: dict = {
                "arm_model": arm.get("model_path"),
                "arm_macro_f1": arm["macro_f1_valid_cds"],
                "baseline_macro_f1": b["macro_f1_valid_cds"],
                "raw": {"sfr_p0.3": arm["sfr"]["p0.3"],
                        "mfr_p0.3": arm["missense_flip_rate"]["p0.3"],
                        "mfr_minus_sfr_p0.3":
                            arm["missense_minus_synonymous"]["p0.3"],
                        "esr_missense_over_syn":
                            arm["embedding_shift"]["ratio_missense_over_synonymous"]},
                "paired": {},
            }
            for m in METRICS:
                r = paired_bootstrap(row_series(b["per_row"], m),
                                     row_series(arm["per_row"], m), groups,
                                     args.reps, args.boot_seed, METRICS[m])
                if r:
                    res["paired"][m] = r
            for m, (a, bb, better) in DERIVED.items():
                r = paired_bootstrap(derived_series(b["per_row"], a, bb),
                                     derived_series(arm["per_row"], a, bb), groups,
                                     args.reps, args.boot_seed, better)
                if r:
                    res["paired"][m] = r
            # Flip distance, if both sides exist for this seed.
            bf = base_flips.get(seed)
            af_path = arm_flips.get(label, {}).get(seed)
            af = load(af_path) if af_path else None
            if bf and af:
                bg = flip_groups(bf)
                bf_flip, bf_dist = flip_series(bf)
                af_flip, af_dist = flip_series(af)
                r = paired_bootstrap(bf_flip, af_flip, bg, args.reps, args.boot_seed,
                                     "higher")
                if r:
                    res["paired"]["flip_within_budget"] = r
                r2 = paired_bootstrap(bf_dist, af_dist, bg, args.reps, args.boot_seed,
                                      "lower")
                if r2:
                    res["paired"]["flip_distance"] = r2
            per_seed[str(seed)] = res
            d = res["paired"].get("mfr_minus_sfr_p0.3")
            print(f"  {label} seed {seed}: MFR-SFR {res['raw']['mfr_minus_sfr_p0.3']:+.4f}"
                  + (f"  paired diff {d['diff']:+.4f} "
                     f"[{d['lo95']:+.4f}, {d['hi95']:+.4f}]" if d else ""))
        # ---- across-seed summary ----
        summary: dict = {"n_seeds": len(per_seed), "per_seed": per_seed}
        for metric in ("mfr_minus_sfr_p0.3", "sfr_p0.3", "flip_within_budget"):
            diffs = [v["paired"][metric]["diff"] for v in per_seed.values()
                     if metric in v["paired"]]
            if not diffs:
                continue
            better = DERIVED.get(metric, (None, None, METRICS.get(metric, "lower")))[-1]
            excludes = [v["paired"][metric] for v in per_seed.values()
                        if metric in v["paired"]]
            if better == "lower":
                sig = sum(1 for r in excludes if r["hi95"] < 0)
            else:
                sig = sum(1 for r in excludes if r["lo95"] > 0)
            summary.setdefault("metrics", {})[metric] = {
                "direction_expected": better,
                "diffs": diffs,
                "median_diff": statistics.median(diffs),
                "min_diff": min(diffs), "max_diff": max(diffs),
                "n_seeds": len(diffs),
                "n_seeds_ci_excludes_zero_in_expected_direction": sig,
                "all_seeds_agree_in_sign": (all(d < 0 for d in diffs)
                                            or all(d > 0 for d in diffs)),
            }
        summary["between_seed_interval"] = (
            "not computed: with "
            f"{len(per_seed)} seeds a between-seed SD has {max(0, len(per_seed) - 1)} "
            "degrees of freedom and its interval is dominated by its own uncertainty. "
            "The evidence n=3 supports is the replication count above, not a pooled "
            "interval. Rows were deliberately NOT pooled across seeds either: that would "
            "treat three independently trained models as three observations of one model "
            "and discard the between-model variance these replicates exist to measure.")
        out["arms"][label] = summary

    out["timestamp_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
