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

Embedding shift (‖h(variant) − h(anchor)‖, mean over valid CDS at p=0.3),
corrected after the pooling bug was found:

| condition | shift | 95% CI (ARO-clustered) |
|---|---|---|
| synonymous | 2.000 | [1.865, 2.165] |
| missense | **2.679** | [2.418, 3.197] |
| destructive (frameshift/nonsense) | **0.166** | [0.160, 0.175] |

Key contrasts:

- **MFR − SFR = +0.0490** (0.1247 vs 0.0758). CIs do not overlap.
- **SFR − CFR = +0.0193**, and at p=0.05 and p=0.1 the sign is *negative*
  (−0.0038, −0.0009).
- **ESR missense/synonymous = 1.340**, CIs [2.418, 3.197] vs [1.865, 2.165] — do
  not overlap, so the direction is not sampling noise.
- **ESR destructive/synonymous = 0.083** — the proposal's metric, and it lands an
  order of magnitude below the 1 the proposal wanted.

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

**2. DFR is broken as a within-model metric, and DFR < SFR is the proof.**
The proposal wants DFR high and SFR low. Measured, DFR (0.0023) is ~33x *below*
SFR (0.0758) — the opposite ordering. The cause is not model behaviour but
construction: a synonymous recoding at p=0.3 changes ~98 nucleotides, a frameshift
changes exactly 1. The model is being asked to react more strongly to a 1-nucleotide
edit than to a 98-nucleotide edit, and "does my prediction change" is largely
tracking edit magnitude. DFR is reported for completeness and is not used as
evidence anywhere downstream.

> **Refined by M7.** An earlier draft of this finding implied DFR was essentially
> noise. It is not. Nucleotide Transformer v2, on this same split, gives DFR 0.0375
> with frameshift alone at 0.0680 — 34x DNABERT-2's. So DFR demonstrably carries
> model information, and what is actually wrong with it is narrower and more
> specific: **DFR and SFR cannot be compared to each other inside one model** as
> robustness-versus-sensitivity, because their edit sizes differ ~30x. Across models
> DFR is informative; within a model it is misleading. The demotion in favour of MFR
> stands, since MFR is size-matched, but see `M7_NT_BASELINE_REPORT.md` finding 5.

**3. MFR is the metric that works, and the model does have some biological signal.**
`missense_recode` edits exactly the same codon positions under the same seed as
`synonymous_recode`; the only difference is whether the amino acid changes. MFR is
1.6x SFR with non-overlapping CIs. So the model does respond more to protein-
changing edits than to protein-preserving ones at matched edit size — there is
something genetic-code-shaped in there. It is weak (0.12 vs 0.08), but it is real
and it is the right sign.

**4. The corrected embedding geometry agrees with the classification geometry, and
confirms finding 2 numerically.**

*This finding previously read the opposite way.* The first version reported
missense/synonymous = 0.979 < 1 and concluded that the classifier head was doing
work the representation was not. That was an artifact of a pooling bug:
`out.hidden_states[-1]` was read as "last layer", but DNABERT-2's custom model
returns `hidden_states` as a single `(B, L, H)` tensor, so `[-1]` selected the last
**sequence in the batch**, and the masked mean then broadcast `(L, H)` against a
`(B, L, 1)` mask. Every "pooled embedding" was a function of one arbitrary batch
member, moving ~3.9 on vectors of norm ~4.4 when its padding partner changed. Flip
rates, macro-F1 and all of M4 are unaffected — logits were verified
padding-invariant to 1e-6, and re-running the whole evaluation after the fix
reproduces every flip rate bit-for-bit. See `history.md`.

With correct pooling the ratio is **1.340** with non-overlapping CIs. There is no
head-versus-representation paradox. Corrected, the embedding numbers say two useful
things:

- **At matched edit size the model does have genetic-code structure.** Missense
  edits — same codon positions, same number of edits, only the amino-acid outcome
  differing — displace the representation 34% further than synonymous ones. That is
  the representation-level counterpart of MFR > SFR, so the fragility is not a total
  failure to respect the genetic code; the signal is present but weak (2.68 vs 2.00
  on a representation of norm ~4.4).
- **The proposal's ESR metric fails, for the construction reason in finding 2.**
  Destructive/synonymous = 0.083: frameshift and nonsense variants move the
  embedding **12x less** than synonymous recodings, not more. The proposal defines
  this ratio as "higher is better" and expects it above 1. It cannot be, given that
  a frameshift is a 1-nucleotide edit and a p=0.3 recoding is ~98 nucleotides. ESR
  on these two conditions is an edit-size meter wearing a biology label, exactly
  like DFR. This is the strongest evidence in M3 that the destructive arm needed
  redefining, and it is why MFR carries the sensitivity claim here.

Pre-fix and post-fix numbers are not comparable; the pre-fix file is kept as
`robustness_dnabert2_card_test_BADPOOL.json` so the size of the error is auditable
(4.83 → 2.00 for the synonymous shift).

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
| DFR does not go down | MFR does not fall, **and** ESR missense/synonymous rises above its baseline of 1.340 |

The third row is the substantive change, and the anti-collapse requirement the
proposal itself names ("a model that ignores its input will get a perfect SFR") is
exactly why MFR must be held rather than relaxed: SFR can always be driven to zero
by a model that stops responding, and MFR is what forbids that.

One consequence of the corrected baseline worth stating plainly: an earlier draft
of this project set M5's target as "push the missense/synonymous ESR ratio above 1".
The corrected baseline is already 1.340, so that target would have been met by doing
nothing. The target is now *increase* the ratio from 1.340, which is a real and
falsifiable bar. This is the second time the pre-fix embedding numbers would have
led to a wrong experimental decision — the first was concluding the representation
carried no genetic-code signal.

## Deviations from the proposal

1. **Added CFR (random control) and MFR (missense).** Neither was in the proposal.
   Without CFR, finding 1 is invisible; without MFR, there is no size-matched
   destructive measure at all.
2. **DFR demoted to a reported-but-unused metric**, for the reason above.
3. **ESR reported as two ratios** (destructive/synonymous and missense/synonymous)
   rather than the proposal's single destructive/synonymous ratio. The corrected
   numbers show why this mattered: the proposal's ratio is 0.083 and the matched one
   is 1.340. Reporting only the proposal's metric would have concluded the model has
   no genetic-code structure in its representations, when the matched comparison
   says it does.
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
