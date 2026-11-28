# M3 — Robustness harness and baseline fragility

Date: 2026-11-28 · Commit `5310c7a` · Job 34913673
Machine-readable: `results/robustness_dnabert2_card_test.json` · Detail: `results/CARD_ROBUSTNESS_REPORT.md`

## What the proposal asked for

> Nov 3 — Robustness eval code done, baseline fragility (SFR, DFR) measured.

Five metrics: SFR (lower better), DFR (higher better), minimum flip distance
(higher better), embedding shift rate (higher better), macro-F1 on unedited
sequences.

## What was built

`scripts/eval_robustness.py` — one forward pass per (sequence, variant) pair over
the frozen test split, 5 variants per sequence at p ∈ {0.05, 0.1, 0.3}, reporting:

| metric | definition |
|---|---|
| **SFR** | P(ŷ(x⁺) ≠ ŷ(x)) — synonymous recoding, protein identical |
| **CFR** | P(ŷ(x⁰) ≠ ŷ(x)) — random nucleotide substitutions, *no* protein guarantee |
| **MFR** | P(ŷ(x⁻) ≠ ŷ(x)) — missense recoding, same positions as x⁺, protein changed |
| **DFR** | P(ŷ(x^dest) ≠ ŷ(x)) — frameshift / nonsense |
| **ESR** | E‖h(x⁻)−h(x)‖ / E‖h(x⁺)−h(x)‖ — embedding shift ratio |
| **macro-F1** | on unedited sequences |

Embeddings are the attention-masked mean of the last hidden layer, not
`pooler_output` — the checkpoint's `bert.pooler.dense` is randomly initialised at
load because the pretrained model is a masked LM, so the pooler is an untrained
head rather than a representation.

Confidence intervals bootstrap over **ARO groups / genome groups**, not over rows,
using the M2.5 sidecars. Row-level bootstrapping would be wrong here: the test
split has 941 distinct ARO groups across 944 positives, so several genes share a
family, and a flipped prediction is likely to be shared by that family's other
members. Row-level CIs would be spuriously narrow.

18 unit tests in `scripts/test_eval_metrics.py` cover the metric arithmetic.

## Results — DNABERT-2 baseline, test split, p=0.3

Macro-F1 on unedited sequences: **0.9666**.

| rate | value | 95% CI (ARO-clustered) |
|---|---|---|
| SFR (synonymous) | 0.0758 | [0.0489, 0.0994] |
| CFR (random control) | 0.0565 | [0.0470, 0.0731] |
| MFR (missense) | **0.1247** | [0.1132, 0.1421] |
| DFR frameshift | 0.0020 | [0.0010, 0.0035] |
| DFR nonsense | 0.0026 | [0.0013, 0.0048] |

Key contrasts:

- **MFR − SFR = +0.0490** (0.1247 vs 0.0758). CIs do not overlap.
- **SFR − CFR = +0.0193**, and at p=0.05 and p=0.1 the sign is *negative*
  (−0.0038, −0.0009).
- **ESR missense/synonymous = 0.979** — below 1.
- **ESR destructive/synonymous = 1.060**.

Dose response, SFR: 0.0058 (p=0.05, ~16 nt) → 0.0132 (p=0.1, ~33 nt) → 0.0758
(p=0.3, ~98 nt).

## Findings

**1. The model is fragile to harmless edits, but the headline number is not clean.**
7.6% of synonymous recodings flip the prediction. But the *unconstrained* random
control flips 5.6%, and at low p the control flips **more** than the synonymous set.
A synonymous recoding is a strict subset of "random nucleotide substitutions" in
edit-size terms, so the model is nearly as happy to change its mind about edits with
no biological meaning at all as about edits chosen to preserve the protein. The
fragility is largely generic edit sensitivity, not a specific failure to respect
the genetic code. That is a weaker and more honest claim than "the model ignores
synonymy", and the control is what makes it visible.

**2. DFR is broken as a metric, and DFR < SFR is the proof.**
The proposal wants DFR high and SFR low. Measured, DFR (0.0023) is ~33x *below*
SFR (0.0758) — the opposite ordering. The cause is not model behaviour but
construction: a synonymous recoding at p=0.3 changes ~98 nucleotides, a frameshift
changes exactly 1. The model is being asked to react more strongly to a 1-nucleotide
edit than to a 98-nucleotide edit, and "does my prediction change" is largely
tracking edit magnitude. DFR is reported for completeness and is not used as
evidence anywhere downstream.

**3. MFR is the metric that works, and the model does have some biological signal.**
`missense_recode` edits exactly the same codon positions under the same seed as
`synonymous_recode`; the only difference is whether the amino acid changes. MFR is
1.6x SFR with non-overlapping CIs. So the model does respond more to protein-
changing edits than to protein-preserving ones at matched edit size — there is
something genetic-code-shaped in there. It is weak (0.12 vs 0.08), but it is real
and it is the right sign.

**4. The embedding geometry contradicts the classification geometry.**
ESR missense/synonymous = 0.979 < 1: in representation space, protein-*changing*
edits move the embedding slightly *less* than protein-preserving ones. Yet at the
logit level missense flips 1.6x more often. The classifier head is therefore doing
work the representation is not — the flip-rate asymmetry is not inherited from
embedding structure. This is the most interesting result in M3, because it says
precisely where M5 has to intervene: the representation, not the head. It also
means the proposal's ESR metric, defined as destructive/synonymous, would have
reported 1.06 ("looks fine") and hidden this.

**5. Fragility concentrates on the resistance class in the opposite direction to
naive expectation.** Among label=0 (non-resistant) rows, SFR = 0.100; among
label=1, SFR = 0.051. Recoding a *non*-resistance gene is twice as likely to make
the model call it resistant as recoding a resistance gene is to make it lose the
call. For a clinical screen, false positives from sequence-level noise is the
operationally bad direction, and it is the dominant one.

## Expected vs. found

The proposal expected SFR to be the informative fragility measure and DFR to be its
matched sensitivity measure. Found: SFR is informative only next to a control
(which the proposal did not specify), and DFR is confounded by construction and had
to be replaced by MFR. The proposal's planned "success" test is discussed below.

## The proposal's success criterion is unreachable, as written

> successful if SFR drops by at least 10 points from baseline, macro-F1 stays
> within 2 points, and DFR does not go down.

With baseline SFR = 0.0758, a 10-point drop requires SFR ≤ −0.024. Impossible for
any model. The criterion was written before SFR was measured — reasonable, but it
has to be restated before M5 can be judged against it. Restated, keeping the
intent (a real robustness gain, no capability loss, no collapse):

| original | restated |
|---|---|
| SFR drops ≥ 10 points | SFR drops by a significant margin under the ARO-clustered CI, **and** MFR − SFR widens |
| macro-F1 within 2 points | unchanged — 0.9666 → ≥ 0.947 |
| DFR does not go down | MFR does not go down, and ESR missense/synonymous rises above 1 |

The third row is the substantive change, and the anti-collapse requirement the
proposal itself names ("a model that ignores its input will get a perfect SFR") is
exactly why MFR must be held rather than relaxed: SFR can always be driven to zero
by a model that stops responding, and MFR is what forbids that.

## Deviations from the proposal

1. **Added CFR (random control) and MFR (missense).** Neither was in the proposal.
   Without CFR, finding 1 is invisible; without MFR, there is no size-matched
   destructive measure at all.
2. **DFR demoted to a reported-but-unused metric**, for the reason above.
3. **ESR reported as two ratios** (destructive/synonymous and missense/synonymous)
   rather than the proposal's single destructive/synonymous ratio, because the
   single ratio hides finding 4.
4. **ARO-clustered bootstrap CIs.** The proposal asks for bootstrap CIs "on the
   per-class results"; clustering by ARO group is the version that is actually
   valid for a metric whose unit of exchangeability is a gene family, not a row.
5. **Binary task only.** MEGARes multi-class deferred by user decision. The
   proposal's macro-F1 justification ("largest class covers over 54%") does not
   apply to a balanced binary split, where macro-F1 = accuracy = balanced accuracy;
   macro-F1 is still reported for continuity with the proposal.

## Reproduce

```bash
sbatch --wait scripts/eval_card_robustness.sbatch
python3 scripts/test_eval_metrics.py            # 18 metric unit tests
```

## Known limitations

- One seed, one model. The proposal specifies 4 configurations × 2 backbones ×
  2 datasets × 3 seeds; only DNABERT-2 on CARD binary exists so far.
- 5 variants per sequence. Flip rates are Monte-Carlo estimates with that many
  draws; the CI already accounts for gene-level variance but not for variant-draw
  variance.
- Sequences longer than 512 tokens are truncated, so for the longest genes the
  measured flip rate is over a partial view.
- The 25 non-CDS test rows are excluded from all flip-rate denominators; both
  macro-F1 denominators (all rows 0.96663, valid CDS 0.96670) are reported.
