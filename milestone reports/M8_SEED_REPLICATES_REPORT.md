# M8 — Seed replicates

## Why this milestone exists

Every number published in M1–M7 came from **one** training seed: 42, `train.py`'s default,
which the launch scripts used by omission rather than by choice. The proposal specifies
three seeds.

This mattered more than a formality because the corrected intervals are wide. The baseline's
`MFR − SFR` at p=0.3 is −0.0161 with a 95% interval of [−0.0454, +0.0276]. An interval that
wide does not establish an absence; it establishes that anything from a moderate inversion
to a moderate effect of the originally-claimed size is compatible with the data. "Not
detected" was not "absent", and the difference between those two sentences is the entire
content of the project's central negative result.

## Design

Three seeds — 42 (published), 7, 13 — for three arms: baseline CE fine-tune, contrastive
(λ=1.0, p=0.5, τ=0.1), hard-positive mining. Sixteen jobs: 6 trainings, 12 evaluations
(robustness and flip distance). `scripts/run_seed_replicates.sh`.

**What varies:** model initialisation and epoch shuffling order.

**What does not vary, deliberately:** the *variant* seed stays at 0.
`eval_robustness.py` derives every recoding from `(seed, row, p, j)` where `seed` is the
variant seed, not the model. So all three replicates are scored on **identical recodings of
identical genes**, and every cross-seed comparison is paired. Without this, comparing seeds
would partly compare two different random variant sets.

The mined hard positives are reused unchanged rather than re-mined per seed. They were mined
from the seed-42 baseline at variant seed 0; re-mining would make the arms differ in more
than the training seed.

**Aggregation, and two things it refuses to do.** `scripts/aggregate_seeds.py` runs the
ARO-clustered paired bootstrap separately per seed. It does **not** pool rows across seeds —
that would treat three independently trained models as three observations of one model and
discard exactly the between-model variance the replicates exist to measure. It also does
**not** report a between-seed interval: with three seeds the between-seed SD has two degrees
of freedom and its interval is dominated by its own uncertainty.

## Result: the two headline claims replicate

Contrastive arm, paired difference vs the baseline trained with the same seed:

| seed | SFR p=0.3 | MFR p=0.3 | **MFR − SFR** | macro-F1 (arm / baseline) |
|---|---|---|---|---|
| 7 | −0.0730 [−0.1064, −0.0152] | +0.0167 [−0.0140, +0.0558] | **+0.0897 [+0.0349, +0.1558]** | 0.9646 / 0.9624 |
| 13 | −0.0916 [−0.1553, −0.0106] | +0.0361 [+0.0103, +0.0738] | **+0.1276 [+0.0703, +0.2013]** | 0.9613 / 0.9683 |
| 42 | −0.0395 [−0.0565, −0.0140] | +0.0323 [+0.0105, +0.0590] | **+0.0718 [+0.0408, +0.1101]** | 0.9651 / 0.9667 |

**SFR reduction: 3/3 seeds, interval excludes zero in every one, signs agree.**
**MFR − SFR becoming positive: 3/3 seeds, interval excludes zero in every one, signs agree.**

The hard-positive arm replicates both as well (+0.1199, +0.1364, +0.0738), which does *not*
resurrect M6 — M6's question was whether mining beats random positives, and M12 shows it
doing slightly worse on the fragile genes.

The accuracy cost is not the consistent small penalty M5 reported. It is −0.0016, +0.0022
and −0.0070 across the three seeds: one seed improved. "Costs 0.58 macro-F1 points" was a
single-seed observation, and the honest statement is that the cost is within noise at n=3.

## Result: what does not replicate

**Flip-within-budget: 0/3 seeds, and the signs do not even agree** (−0.0011, +0.0075,
−0.0150). This is worth sitting with, because it looks like a contradiction with the SFR
result and is not one:

- SFR asks: of five *randomly drawn* synonymous variants each changing ~97 nucleotides, what
  fraction flip the prediction?
- Flip-within-budget asks: can a *targeted greedy search* find some set of ≤12 single-nucleotide
  synonymous edits that flips this gene?

The intervention suppresses the first and leaves the second untouched. Contrastive training
makes random silent mutations unlikely to change the answer; it does not make the gene
harder to attack when the attacks are chosen adversarially. That is a real limitation of the
method and it is the one the proposal's framing least anticipated. M12 refines it: the
genes that flipped on one edit do move rightward (20/20 at d=1 → 1/20), but the aggregate
fraction flipvable within 12 edits does not budge.

## The baseline's own seed-to-seed spread

This is the number that changed how two earlier reports should be read.

| seed | SFR p=0.3 | MFR p=0.3 | MFR − SFR | macro-F1 |
|---|---|---|---|---|
| 42 | 0.0758 [0.0489, 0.0994] | 0.0597 | −0.0161 [−0.0454, +0.0276] | 0.9667 |
| 7 | 0.1135 [0.0427, 0.1613] | 0.0673 | −0.0462 [−0.1031, +0.0270] | 0.9624 |
| 13 | 0.1251 [0.0454, 0.1939] | 0.0611 | −0.0640 [−0.1218, +0.0034] | 0.9683 |

**M3's headline SFR of 0.0758 was the least fragile of three seeds.** The other two are
50–65% higher. The qualitative claim — the baseline is substantially fragile to silent
mutations — is if anything understated, but the specific number quoted in four reports is
the low end of the seed distribution and should not be quoted as though it were typical.

**M3's null verdict survives, sharpened.** `MFR − SFR` is negative in 3/3 seeds
(−0.016, −0.046, −0.064) but its interval excludes zero in **0/3**. So: no evidence of
genetic-code discrimination, and a consistent hint of *inversion* — the model is if anything
more likely to flip from a silent edit than from a protein-changing one — not established.
Seed 13 comes closest, with an upper bound of +0.0034.

## A ceiling on what three seeds can show

A sign-consistency argument over three seeds has a floor of 1/8 = 0.125: **no amount of sign
agreement across three seeds can reach p < 0.05.** The 3/3 agreement above is therefore not
itself a significance statement, and the replication count is not a substitute for one. What
carries the result is that each seed independently has an interval excluding zero, which is a
stronger statement than agreement in sign.

Worth stating because "replicated in 3 of 3 seeds" reads like a p-value to most readers and
is not one.

## Reproducing

```sh
sh scripts/run_seed_replicates.sh 7 13
python scripts/aggregate_seeds.py \
  --baseline 42=results/robustness_baseline_fixed_test.json \
  --baseline 7=results/robustness_baseline_s7_test.json \
  --baseline 13=results/robustness_baseline_s13_test.json \
  --arm contrastive:42=... --arm contrastive:7=... --arm contrastive:13=... \
  --reps 2000 --out results/seed_replicates.json
```

`scripts/aggregate_seeds.py` had a bug worth recording: it built its row→group map with
`enumerate(dict)`, which yields the dict's *keys*, so every row became its own cluster and
the ARO-clustered bootstrap silently degraded to the row-wise one. It reproduced the
published point estimate exactly and narrowed the interval 2.8-fold. Caught by comparing
`n_clusters` against the artifact that published the number. See
`test_aggregator_grouping` in `scripts/test_eval_metrics.py`.
