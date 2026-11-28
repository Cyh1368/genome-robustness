# M4 — Minimum flip distance under synonymous-only edits

Date: 2026-11-28 · Job 34919161 (H100, ~7 min, 355,770 queries)
Machine-readable: `results/flip_distance_dnabert2_card_test.json`

## What the proposal asked for

> **Minimum flip distance** (higher is better) is the lowest number of synonymous
> substitutions needed to flip a prediction, estimated by greedy search under a
> query budget inspired by DeepFool. This will say how far the model sits from its
> decision boundary when only synonymous edits are permitted.

## Method

`scripts/flip_distance.py`. For every valid-CDS test row, starting from the
unedited sequence:

1. Pick up to `candidates_per_step` recodable codon positions at random.
2. For each, try every synonymous alternative codon.
3. Apply the single edit that most reduces the classification margin
   (logit of the true class minus logit of the other class).
4. Stop when the predicted class changes; otherwise repeat, up to `budget`.

Greedy margin reduction is the DeepFool idea adapted to a discrete, structured
perturbation set: the allowed moves are codon substitutions that preserve the
protein, not steps in an ℓp ball.

Settings: `budget=12`, `candidates_per_step=16`, 1863 valid CDS, 355,770 model
queries (~191 per sequence).

Two controls are built in, because a bare distance number is not interpretable:

- **Random-synonymous control**: at each distance *d*, apply *d* random synonymous
  edits instead of the greedy ones. This separates "the model is close to the
  boundary" from "many edits eventually move the sequence somewhere unusual".
- **`candidate_coverage_per_step`**: reports what fraction of the search space the
  greedy step actually examined, so the approximation is quantified rather than
  hidden.

Search runs only over rows the model classifies correctly at baseline (1843 of
1863 entered the search; the 20 already-wrong rows have no meaningful distance).

## Results

**20.5% of test genes flip within 12 synonymous edits** (382 / 1863; ARO-clustered
95% CI [0.191, 0.224]). The remaining **79.5% are right-censored at ≥ 12** — the
budget was exhausted, not the search space.

Distance histogram among the 382 that flipped:

| d | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| n | 20 | 12 | 15 | 23 | 24 | 33 | 37 | 38 | 46 | 45 | 44 | 45 |

Greedy vs. the random-synonymous control, cumulative fraction flipped by distance:

| d | greedy | random | gap |
|---|---|---|---|
| 1 | 0.0107 | 0.0021 | +0.0086 |
| 4 | 0.0376 | 0.0043 | +0.0333 |
| 8 | 0.1084 | 0.0059 | +0.1025 |
| 12 | **0.2050** | **0.0075** | **+0.1975** |

By label: non-resistant rows 183/941 = 19.4% (median 8), resistance rows
199/922 = 21.6% (median 8).

Search quality: mean 289.9 recodable positions per sequence, 16 tried per step =
**5.5% coverage per step**.

## Findings

**1. The worst case is far closer to the boundary than the typical case, by a
factor of 27.** A random 12-edit synonymous recoding flips the model 0.75% of the
time; the greedy search flips it 20.5% of the time with the same edit budget. This
is the proposal's central premise confirmed quantitatively — "robustness is
fundamentally a worst-case metric" — and it is the single most useful number in
this milestone. It also retroactively justifies M3's low SFR: SFR samples recodings
at random, so M3 was measuring the typical case. Both numbers are correct; they
answer different questions.

**2. Twenty genes flip from a single synonymous substitution.** Distance 1 means
one codon, changed by one or two nucleotides, with the protein bit-for-bit
identical. Those 20 rows are the case-study material the proposal asks for ("examine
genes where a single synonymous substitution flips the baseline prediction") and
they are now identified by row, ARO group, and the specific codon edited, in
`per_sequence` inside the JSON.

**3. The distance distribution is not concentrated — it is roughly flat and
slightly increasing.** If fragility were a few pathological genes, the histogram
would spike at small *d*. Instead the mass sits at 8–12. The model is not brittle
on a handful of outliers; for the genes that are vulnerable, they are vulnerable at
moderate distances. That matters for M6: mining has to search reasonably deep, and a
budget of 2–3 edits would find almost nothing (only 47 of 382 flips are at d ≤ 4).

**4. Worst-case fragility is symmetric across classes, unlike typical-case
fragility.** M3's SFR was asymmetric (10.0% for non-resistant vs 5.1% for
resistance genes). Here it is 19.4% vs 21.6% — essentially equal, with identical
medians. So the class asymmetry M3 found is a property of random recodings, not of
where the boundary sits. That is a genuinely new result from having the second
instrument, and it changes the interpretation of M3's finding 5: the operational
concern (noise turning non-resistance genes into false resistance calls) is about
the *typical* edit, not the adversarial one.

**5. These distances are upper bounds.** At 5.5% coverage per step the greedy
search sees a small slice of the ~290 recodable positions. Reported distances can
only overestimate the true minimum, so 20.5% is a *lower* bound on the fraction of
genes within 12 edits of a flip, and the histogram is biased toward larger values.
The control makes this bearable — greedy beats random by 27x at the same budget —
but it means the honest claim is "at least a fifth of genes are within 12 edits",
not "exactly 20.5%".

## Expected vs. found

The proposal expected minimum flip distance to be a useful scalar. It is, but only
as a censored distribution plus a control; the "median flip distance = 8" that the
JSON also reports is misleading read on its own, because it conditions on having
flipped and silently drops the 79.5% that never did. The report therefore leads
with the censored fraction.

The proposal also expected this metric to be the arena where hard-mined positives
beat random ones ("we also expect hard-mined positives to beat the random ones for
minimum flip distance, as that metric is about worst-case edits, which is exactly
what we will mine for"). That comparison is M6's, and this harness is the instrument
for it.

## Deviations from the proposal

1. **Added the random-synonymous control at every distance.** Not in the proposal.
   Without it, "20.5% flip within 12 edits" has no reference point — 12 edits is
   ~40 nucleotides, so some movement is expected by construction.
2. **Report the censored distribution, not a mean or median.** The proposal names
   "the lowest number of synonymous substitutions needed" as though every sequence
   had one. Most do not within budget.
3. **Added `candidate_coverage_per_step`.** To make the greedy approximation
   auditable.
4. **Budget 12 / 16 candidates per step.** Chosen for wall-clock: 355,770 queries
   took ~7 minutes on one H100. A full-coverage step would be ~18x more queries per
   step (~1.1M), i.e. ~2 hours, which is affordable for a targeted rerun on the
   flipped subset but not for the full grid the proposal plans.

## Reproduce

```bash
sbatch --wait scripts/run_card_flip_distance.sbatch
```

## Known limitations

- Greedy, not optimal; distances are upper bounds (finding 5).
- Budget 12 right-censors 79.5% of rows, so the true distance distribution beyond
  12 is unknown. Given finding 3, a budget of ~20 would likely move the censored
  fraction substantially and is worth one run before the final report.
- Only DNABERT-2 on CARD binary.
- The search optimises margin, so a flip can be "achieved" by a sequence that is
  biologically odd in ways the metric does not see (e.g. extreme GC). The
  synonymous constraint rules out protein changes, which is the guarantee that
  matters for the claim, but it does not rule out all distribution shift — codon
  bias again.
