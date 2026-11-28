# M6 — Hard-positive mining

> **Retrained 2026-11-28.** The mining step is unaffected — `mine_hard_positives.py`
> generates only *synonymous* positives, which the `missense_recode` fix does not touch,
> so `data/mined/train_hard_p0.5.tsv` was reused rather than re-mined. But this arm's
> **negatives** were the contaminated ones, so every number below is being replaced.
> The headline claim here (worst-case flip distance improves) is measured on synonymous
> edits and so is methodologically sound; what changes is the model it is measured on.
> See `INVALIDATION_missense_recode.md`.

Date: 2026-11-28 · Mine job 34924808 (reused) · Train jobs 34924946 (contaminated),
34956650 (corrected)
Code: `scripts/mine_hard_positives.py`, `scripts/mine_card_hard_positives.sbatch`

## A naming correction first

The proposal's section is headed "Hard negative mining", but the thing it describes
mining is a **hard positive**:

> we will go codon by codon and keep synonymous substitutions that move embeddings
> the most (‖h(x) − h(x⁺)‖), then train on those

and its four-arm comparison says "contrastive fine-tuning with hard-mined
**positives**". Those are the same objects, and they are positives: synonymous
recodings are legitimately the same class, and the ones the model drifts away from
are precisely the pairs the contrastive term is failing to bind. The hard *negative*
needs no mining — the missense recoding is hard by construction, being nearly the
same string with a different protein. This report mines positives, per the described
method rather than the heading.

## Method

For each training gene, draw K = 32 synonymous recodings at the training p, score
each by ‖h(x) − h(x_k)‖, keep the argmax as the positive. Candidate 0 is recorded
separately as the random reference — an unbiased single draw.

This is a one-shot ranking, deliberately not the greedy chained search from M4. That
one minimises the classification margin to find flips; this ranks by embedding
displacement to find drift. Related, different targets, and the proposal specifies
embedding displacement here.

Embeddings come from `eval_robustness.encode`, imported rather than reimplemented,
so shift magnitudes are on the same scale as M3's. A local copy would have been free
to drift and silently break that comparison — which is exactly the failure that
happened before the import was used (see below).

Cost: 285,186 forward passes over 8637 valid-CDS train rows in ~5 minutes on one
H100. `mine_hard_positives.py` rejects `--split test` outright.

## Mining statistics (p=0.5, K=32, train split only)

| quantity | value |
|---|---|
| random single-draw shift | 3.203 mean, 2.296 median |
| mined hard-positive shift | **6.375 mean, 6.544 median** |
| ratio | 1.99 |
| edited codons | 143.5 mean, 402 max |
| frac where best-of-32 beats candidate 0 | 0.9694 |

**The last row is a trap, and it is worth stating why.** With K = 32 i.i.d.
candidates, P(candidate 0 is the maximum) = 1/32, so the expected value of "best of
32 beats candidate 0" is 31/32 = **0.96875**. Observed: 0.96943. The statistic is
indistinguishable from its own null, because taking a maximum over K beats a single
draw by construction. It says nothing about whether mining found anything.

The informative statistic is the *magnitude*: mined positives displace the
representation **2.0x** further than a random draw, and the mined distribution is
much less skewed (median 6.54 vs mean 6.37, whereas the random draws have median 2.30
against mean 3.20). Mining is not finding a few outliers; it is shifting the whole
distribution. Cross-check on the fix: the miner's random-draw mean at p=0.3 was
2.069 against M3's independent 2.000 on a different split — two scripts agreeing is
what caught the pooling bug described in `history.md`.

## Results — hard arm vs M5 random arm (λ=1.0, p=0.5 in both)

Capability (test):

| metric | baseline | random positives | hard positives |
|---|---|---|---|
| macro-F1 | 0.9666 | **0.9698** | 0.9603 |
| MCC | 0.9336 | 0.9398 | 0.9211 |
| dev loss | — | 0.13387 | 0.16631 |

Robustness (test, p=0.3), paired cluster bootstrap vs baseline:

| metric | random arm | hard arm |
|---|---|---|
| SFR | 0.0383 (−0.0375 [−0.0525, −0.0156]) | **0.0347** (−0.0411 [−0.0566, −0.0192]) |
| SFR at p=0.05 | 0.0099 (+0.0041, ns) | 0.0102 (**+0.0044 [0.0013, 0.0069] — worse**) |
| MFR | 0.1210 (ns) | 0.1215 (ns) |
| ESR missense/syn | 2.680 | 2.670 |

Minimum flip distance (test, budget 12), paired:

| quantity | baseline | random arm | hard arm |
|---|---|---|---|
| flipped within 12 edits | 0.2050 | 0.1836 | **0.1728** |
| paired Δ flip fraction | — | −0.0215 [−0.0779, +0.0088] ns | **−0.0322 [−0.0865, −0.0032] improved** |
| paired Δ distance (censored=13) | — | +0.076 [−0.098, +0.352] ns | +0.099 [−0.064, +0.381] ns |
| mean distance among flipped | 7.72 | 7.52 | 7.31 |

## Findings

**1. The proposal's prediction about mining holds in direction, and only the hard arm
reaches significance on flip distance.** The proposal expected hard-mined positives
to beat random ones on minimum flip distance "as that metric is about worst-case
edits, which is exactly what we will mine for". On the fraction of genes flippable
within 12 edits, the hard arm improves significantly (−3.2 points, CI excludes zero)
while the random arm does not (−2.2 points, CI includes zero). Direction agrees with
the proposal.

**2. But the head-to-head comparison the proposal actually wanted is underpowered.**
The hard arm's advantage over the random arm is about 1.0 point on a quantity whose
CI is ~7.5 points wide. Nothing here separates −0.0322 from −0.0215. The defensible
claim is "mining helps on the worst-case metric; random positives do not, at this
sample size" — not "mining beats random positives by 1 point". Three seeds, which the
proposal specifies and which are not done, are what would settle it.

**3. Mining costs accuracy and buys little robustness beyond the random arm.** The
hard arm gives up 0.95 macro-F1 points relative to the random arm (0.9603 vs 0.9698)
and has clearly worse dev loss (0.166 vs 0.134), for a 1-point flip-distance
difference that is not resolved. On a cost-benefit reading, the random-positive arm
from M5 is the better model overall; mining is worth it only if the worst-case metric
is what you care about. That is a real and slightly inconvenient conclusion, and it
contradicts the proposal's expectation that hard mining would be the better arm
outright.

**4. Mining makes small-edit fragility actively worse.** At p=0.05 the hard arm's SFR
rises from 0.0058 to 0.0102, a significant regression (+0.0044, CI [0.0013, 0.0069])
— the only metric anywhere in this project where a trained arm is significantly worse
than the baseline. The mechanism is plausible: mining selects recodings with maximal
embedding displacement, and at p=0.5 that means pushing the model hard on *large*
edits, which does not teach — and may actively erode — invariance to *small* ones.
Combined with M5's finding that even the random arm gains nothing at p=0.05/0.1, the
picture is consistent: contrastive training here buys scale-local invariance, and
aggressive mining narrows the scale at which it works.

**5. The representation effect is identical across arms.** ESR missense/synonymous
2.680 (random) vs 2.670 (hard) — indistinguishable, and both roughly double the
baseline 1.340. Whatever mining changed, it was not the coarse representation
geometry; it changed which pairs the model struggles with at the margin. Consistent
with finding 2's small effects.

## Verdict

The proposal's expectation is **partly confirmed**: mining is the only arm that
significantly improves the worst-case metric, which is the metric the proposal said
mining should target. It is **not confirmed** as "mining is better": the head-to-head
margin is inside the noise, the accuracy cost is real, and small-edit robustness
regresses.

## Deviations from the proposal

1. **Mines positives, not negatives** — following the described method over the
   section heading, as above.
2. **One-shot top-K ranking rather than a per-codon greedy chain.** The proposal says
   "go codon by codon and keep synonymous substitutions that move embeddings the
   most". Scoring every single-codon edit and then composing the top ones is a
   different search from chaining edits greedily; the ranking version is what the
   stated objective (maximise ‖h(x) − h(x⁺)‖) directly asks for, and it is what the
   285k-query budget affords. A greedy chained version would find larger shifts but
   was not run.
3. **K = 32 candidates**, chosen so the whole train split mines in ~5 minutes. The
   proposal's "under a query budget" is satisfied and the budget is reported.
4. **Mined at the dev-selected p = 0.5**, not at the p the first mine happened to
   use. `run_card_contrastive.sbatch` refuses a mined file whose `recoding_p` differs
   from the training p — a mined positive and a generated negative at different edit
   budgets would make the contrast meaningless. The first mine (p=0.3) is retained in
   `data/mined/` but unused.

## Reproduce

```bash
sbatch --wait scripts/mine_card_hard_positives.sbatch        # train split only
sbatch --wait --export=ALL,LAMBDA_CON=1.0,RECODING_P=0.5,TEMPERATURE=0.1, \
       HARD_POSITIVES=$PWD/data/mined/train_hard_p0.5.tsv \
       scripts/run_card_contrastive.sbatch
```

## Known limitations

- Single seed; finding 2 hinges on seed replicates that do not exist yet.
- Flip distance is right-censored at 12, so the paired distance test is dominated by
  the censoring indicator rather than by real distance differences. A budget of ~20
  would make that test meaningful.
- The miner scores candidates under the M2 baseline, as the proposal specifies.
  Two-stage mining (re-mine under the contrastive model) was not run.
