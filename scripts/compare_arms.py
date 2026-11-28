#!/usr/bin/env python3
"""M5/M6: paired comparison of model arms on the frozen CARD test split.

Why paired and not two sets of CIs. Every arm was evaluated on the same frozen
split with variants seeded from (seed, row index, p) -- never from the model -- so
each arm sees bit-identical recodings of bit-identical genes. The runs are paired
observations, not independent samples.

That distinction decides the conclusion here. Baseline SFR is 0.0758 with a
cluster bootstrap CI of [0.0489, 0.0994]; the contrastive arm is 0.0383 with
[0.0272, 0.0503]. The intervals overlap a little, so the naive "do the CIs overlap"
test has to report *inconclusive*. But the dominant variance term in each arm's SFR
is which genes happen to be fragile, and that term is shared between arms and cancels
in the difference. The paired interval on the difference is much narrower.

Bootstrapping still clusters on ARO term / genome group, for the same reason the
per-arm intervals do: a gene family contributes correlated rows, and treating rows
as exchangeable would understate uncertainty.

Usage:
    python scripts/compare_arms.py \
        --baseline results/robustness_dnabert2_card_test.json \
        --arm contrastive=results/robustness_contrastive_card_test.json \
        --arm hard=results/robustness_hard_card_test.json \
        --out results/arm_comparison.json
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

# metric -> better direction. "lower" means a negative difference is an improvement.
METRICS = {
    "sfr_p0.3": "lower",
    "sfr_p0.1": "lower",
    "sfr_p0.05": "lower",
    "cfr_p0.3": "lower",
    "mfr_p0.3": "higher",
    "dfr_combined": "higher",
}
# Derived quantities: computed per row from two stored metrics, so the paired
# bootstrap applies to them too rather than to a difference of two separate CIs.
DERIVED = {
    "mfr_minus_sfr_p0.3": ("mfr_p0.3", "sfr_p0.3", "higher"),
    "sfr_minus_cfr_p0.3": ("sfr_p0.3", "cfr_p0.3", "lower"),
}


def row_series(per_row: dict, metric: str) -> dict:
    return {int(i): v for i, v in per_row[metric].items() if v is not None}


def derived_series(per_row: dict, a: str, b: str) -> dict:
    sa, sb = row_series(per_row, a), row_series(per_row, b)
    return {i: sa[i] - sb[i] for i in sa.keys() & sb.keys()}


def flip_series(doc: dict) -> tuple[dict, dict]:
    """Per-row (flipped-within-budget, censored-adjusted distance) from a flip JSON.

    Censored rows -- those that never flipped inside the budget -- get distance
    budget+1. That is a lower bound on the true distance, so the distance comparison
    is conservative in both directions and the flip-within-budget indicator is the
    primary statistic. M6's report quoted a paired flip-distance CI that no script
    could regenerate; this is that computation, committed.
    """
    budget = doc["budget"]
    flip, dist = {}, {}
    for e in doc["per_sequence"]:
        i = int(e["row"])
        flip[i] = 0.0 if e["censored"] else 1.0
        dist[i] = float(budget + 1) if e["censored"] else float(e["distance"])
    return flip, dist


def flip_groups(doc: dict) -> dict:
    return {int(e["row"]): e["group"] for e in doc["per_sequence"]}


def paired_bootstrap(base: dict, arm: dict, groups: dict, reps: int,
                     seed: int, better: str = "lower"):
    """Cluster bootstrap of mean(arm - baseline) over shared rows."""
    shared = sorted(base.keys() & arm.keys())
    if not shared:
        return None
    by_group: dict[str, list[int]] = defaultdict(list)
    for i in shared:
        by_group[groups.get(i, f"row{i}")].append(i)
    keys = np.array(sorted(by_group))
    rng = np.random.default_rng(seed)
    n = len(keys)

    obs = float(np.mean([arm[i] - base[i] for i in shared]))

    # Pre-index rows to positions so each resample is a vectorised gather instead
    # of a Python loop over a few thousand dict lookups, x2000.
    pos = {v: k for k, v in enumerate(shared)}
    delta = np.array([arm[i] - base[i] for i in shared])
    group_pos = {g: np.array([pos[i] for i in v]) for g, v in by_group.items()}

    samples = np.empty(reps)
    for r in range(reps):
        chosen = keys[rng.integers(0, n, n)]
        idx = np.concatenate([group_pos[g] for g in chosen])
        samples[r] = delta[idx].mean()
    return {
        "n_shared_rows": len(shared),
        "n_clusters": int(n),
        "baseline_mean": float(np.mean([base[i] for i in shared])),
        "arm_mean": float(np.mean([arm[i] for i in shared])),
        "diff": obs,
        "lo95": float(np.percentile(samples, 2.5)),
        "hi95": float(np.percentile(samples, 97.5)),
        # Share of group resamples in which the arm moves the metric the way we
        # would need it to. 0.5 means no signal; 1.0 means every resample agrees.
        "frac_resamples_favouring_arm": float(
            np.mean(samples < 0.0) if better == "lower" else np.mean(samples > 0.0)),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--arm", action="append", default=[])
    ap.add_argument("--reps", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/arm_comparison.json")
    ap.add_argument("--baseline_flip", default="",
                    help="baseline flip_distance JSON; enables the paired "
                         "minimum-flip-distance comparison")
    ap.add_argument("--arm_flip", action="append", default=[],
                    help="name=path.json, matched up with --arm")
    args = ap.parse_args()

    base_doc = json.loads(Path(args.baseline).read_text())
    if "per_row" not in base_doc:
        raise SystemExit(f"{args.baseline} has no per_row block; re-run "
                         f"eval_robustness.py with the current code")
    groups = {int(k): v for k, v in base_doc["per_row_groups"].items()}

    arms = {}
    for spec in args.arm:
        name, path = spec.split("=", 1)
        doc = json.loads(Path(path).read_text())
        arms[name] = doc

    base_flip = None
    if args.baseline_flip:
        base_flip = json.loads(Path(args.baseline_flip).read_text())
    arm_flips = {}
    for spec in args.arm_flip:
        name, path = spec.split("=", 1)
        arm_flips[name] = json.loads(Path(path).read_text())

    out = {"baseline": args.baseline, "arms": {},
           "reps": args.reps, "seed": args.seed,
           "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "note": "paired cluster bootstrap; variants are model-independent so "
                   "arms are paired on identical recodings of identical genes"}

    print(f"baseline: {args.baseline}")
    if base_flip is not None:
        bf, bd = flip_series(base_flip)
        bgroups = flip_groups(base_flip)
    for name, doc in arms.items():
        if base_flip is not None and name in arm_flips:
            af, ad = flip_series(arm_flips[name])
            out["arms"].setdefault(name, {})["flip_distance"] = {
                "flipped_within_budget": paired_bootstrap(
                    bf, af, bgroups, args.reps, args.seed, better="higher"),
                "distance_censored_at_budget_plus_1": paired_bootstrap(
                    bd, ad, bgroups, args.reps, args.seed, better="lower"),
            }
            fd = out["arms"][name]["flip_distance"]
            f0 = fd["flipped_within_budget"]
            print(f"  [{name}] paired flip-within-budget "
                  f"{f0['baseline_mean']:.4f} -> {f0['arm_mean']:.4f}  "
                  f"diff {f0['diff']:+.4f} [{f0['lo95']:+.4f}, {f0['hi95']:+.4f}]")
        series = {m: row_series(doc["per_row"], m) for m in METRICS}
        for dname, (a, b, _) in DERIVED.items():
            series[dname] = derived_series(doc["per_row"], a, b)
        base_series = {m: row_series(base_doc["per_row"], m) for m in METRICS}
        for dname, (a, b, _) in DERIVED.items():
            base_series[dname] = derived_series(base_doc["per_row"], a, b)

        print(f"\n=== {name} vs baseline (paired, {args.reps} group resamples) ===")
        print(f"{'metric':<24}{'baseline':>10}{'arm':>10}{'diff':>10}"
              f"{'95% CI on diff':>24}  verdict")
        res = {}
        directions = {**METRICS, **{k: v[2] for k, v in DERIVED.items()}}
        for metric, better in directions.items():
            r = paired_bootstrap(base_series[metric], series[metric], groups,
                                 args.reps, args.seed, better)
            if r is None:
                continue
            fav = (r["hi95"] < 0) if better == "lower" else (r["lo95"] > 0)
            against = (r["lo95"] > 0) if better == "lower" else (r["hi95"] < 0)
            verdict = "improved" if fav else ("worse" if against else "no change")
            r["better_direction"] = better
            r["verdict"] = verdict
            res[metric] = r
            print(f"{metric:<24}{r['baseline_mean']:>10.4f}{r['arm_mean']:>10.4f}"
                  f"{r['diff']:>+10.4f}"
                  f"{'[' + format(r['lo95'], '.4f') + ', ' + format(r['hi95'], '.4f') + ']':>24}"
                  f"  {verdict}")
        # Merge, don't assign: the flip_distance block is written earlier in this same
        # iteration and a plain assignment silently dropped it from the JSON on the
        # first corrected run -- the paired flip numbers printed to the log and were
        # absent from the file, so the report would have quoted numbers nobody could
        # re-derive.
        out["arms"].setdefault(name, {}).update(res)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
