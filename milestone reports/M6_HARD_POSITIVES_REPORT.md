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

> **Corrected 2026-11-28.** Both arms were retrained with clean negatives. The mined
> positives were reused unchanged — `mine_hard_positives.py` emits only synonymous
> recodings, which the fix does not touch — and the corrected run confirms the mined
> file was actually used this time (`hard-mined positives=8637`; the first corrected
> attempt silently trained a second random arm because the chain passed `HARD=` where
> the script reads `HARD_POSITIVES=`).

Capability (test):

| metric | baseline | random positives | hard positives | was (retracted: random / hard) |
|---|---|---|---|---|
| macro-F1 | 0.9666 | 0.9650 | 0.9592 | ~~0.9698 / 0.9603~~ |
| MCC | 0.9336 | 0.9304 | 0.9185 | ~~0.9398 / 0.9211~~ |

Robustness (test, p=0.3), paired cluster bootstrap vs baseline:

| metric | baseline | random arm | hard arm |
|---|---|---|---|
| SFR | 0.0758 | **0.0363** (−0.0395 [−0.0565, −0.0140]) | 0.0435 (−0.0323 [−0.0471, −0.0138]) |
| SFR at p=0.05 | 0.0058 | 0.0092 (**+0.0034 [+0.0004, +0.0074] worse**) | 0.0111 (**+0.0053 [+0.0004, +0.0100] worse**) |
| MFR | 0.0597 | 0.0920 (**+0.0323 [+0.0105, +0.0590]**) | 0.1011 (**+0.0414 [+0.0193, +0.0691]**) |
| MFR − SFR | −0.0161 | +0.0557 (**+0.0718 [+0.0408, +0.1101]**) | +0.0576 (**+0.0738 [+0.0420, +0.1136]**) |
| CFR | 0.0565 | 0.0614 (ns) | 0.0707 (ns) |
| ESR missense/syn | 1.037 | 2.335 | 2.324 |

Minimum flip distance (test, budget 12), paired:

| quantity | baseline | random arm | hard arm | was (retracted: random / hard) |
|---|---|---|---|---|
| flipped within 12 edits | 0.2050 | **0.1900** | 0.2179 | ~~0.1836 / **0.1728**~~ |
| paired Δ flip fraction | — | −0.0150 [−0.0495, +0.0105] ns | +0.0129 [−0.0453, +0.0467] ns | ~~−0.0215 ns / **−0.0322 [−0.0865, −0.0032] improved**~~ |
| paired Δ distance (censored=13) | — | +0.079 [−0.048, +0.246] ns | −0.172 [−0.373, +0.133] ns | ~~+0.076 ns / +0.099 ns~~ |
| mean distance among flipped | 7.72 | 7.72 | 7.25 | ~~7.52 / 7.31~~ |

## Findings

**1. RETRACTED — the proposal's prediction about mining does not hold once the
negatives are clean.** This finding used to read: "the only arm whose worst-case flip
improvement clears zero is the hard arm (−0.0322 [−0.0865, −0.0032])", and it was the
single surviving quantitative claim in favour of mining anywhere in the project.

Corrected, neither arm's flip-distance change clears zero, and the point estimates have
**swapped order**: the random arm is now 0.1900 (Δ −0.0150 [−0.0495, +0.0105]) and the
hard arm 0.2179 (Δ +0.0129 [−0.0453, +0.0467]) — the hard arm's point estimate is
*worse* than doing nothing, not better. The distance comparison is likewise null for
both.

The mechanism is plausible in hindsight. The contaminated negatives put ~4 premature
stop codons in almost every training negative; mining selects positives that maximise
embedding displacement under the baseline. Together those two choices were pushing the
hard arm's geometry in a direction that happened to make greedy synonymous search less
able to reach the boundary — an effect that had nothing to do with hard positives being
informative. Removing the confound removed the effect.

What remains of mining: nothing that separates it from random positives. It costs
0.58 macro-F1 points relative to the random arm (0.9592 vs 0.9650), is no better on
SFR (0.0435 vs 0.0363), and is worse on worst-case flip distance. The honest reading is
that hard-positive mining, as specified in the proposal, is not worth the extra GPU
hour.

**2. But the head-to-head comparison the proposal actually wanted is underpowered.**
The hard arm's advantage over the random arm is about 1.0 point on a quantity whose
CI is ~7.5 points wide. Nothing here separates −0.0322 from −0.0215. The defensible
claim is "mining helps on the worst-case metric; random positives do not, at this
sample size" — not "mining beats random positives by 1 point". Three seeds, which the
proposal specifies and which are not done, are what would settle it.

**3. Mining costs accuracy and now buys nothing at all.** Corrected, the hard arm gives
up 0.58 macro-F1 points relative to the random arm (0.9592 vs 0.9650) and is no better
on any robustness metric — on worst-case flip distance its point estimate is actually
*worse* than the random arm's (0.2179 vs 0.1900). The retracted version could still
offer "worth it if the worst-case metric is what you care about"; that escape hatch is
gone, because the worst-case metric is precisely where mining lost its edge. On a
cost-benefit reading the random-positive arm from M5 dominates on every axis measured.
This contradicts the proposal's expectation that hard mining would be the better arm,
and it contradicts this milestone's own earlier conclusion.

**4. Mining makes small-edit fragility actively worse — and so does the random arm.** At
p=0.05 the hard arm's SFR rises from 0.0058 to 0.0111, a significant regression (+0.0053
[+0.0004, +0.0100]). The retracted version called this "the only metric anywhere in this
project where a trained arm is significantly worse than the baseline"; corrected, the
random arm regresses significantly too (+0.0034 [+0.0004, +0.0074]), so the regression is
a property of the objective rather than of mining, with mining roughly doubling its size.
The mechanism is plausible: training at p=0.5 pushes the model hard on *large* edits,
which does not teach — and may actively erode — invariance to *small* ones. Combined with
M5's finding, the picture is consistent: contrastive training here buys scale-local
invariance, and aggressive mining narrows the scale at which it works while costing
accuracy.

**5. The representation effect is identical across arms.** ESR missense/synonymous 2.335
(random) vs 2.324 (hard) — indistinguishable, and both more than double the corrected
baseline of 1.037. The retracted numbers were 2.680 / 2.670 against a fake baseline of
1.340; the arm-to-arm conclusion is unchanged, which is a useful negative — the control
bug moved both arms by the same amount, so it could not have produced this particular
agreement. Whatever mining changed, it was not the coarse representation geometry.

## Verdict

**Corrected: the proposal's expectation is not confirmed.** The retracted verdict here
read "partly confirmed: mining is the only arm that significantly improves the worst-case
metric". That single significant improvement was the whole case for mining, and it
disappeared when the training negatives stopped containing premature stop codons.

With clean negatives: mining is not significantly better than random positives on any
metric measured; on worst-case flip distance its point estimate is worse than both the
random arm and the unmodified baseline; it costs 0.58 macro-F1 points relative to the
random arm; and it roughly doubles the small-edit regression that the objective already
produces on its own. The defensible statement is that hard-positive mining, as specified
in the proposal, does not earn its extra GPU hour on this task — and that this milestone's
original positive verdict was an artifact of a broken control rather than a weak signal
the method genuinely produced.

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
