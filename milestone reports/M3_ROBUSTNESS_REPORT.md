# M3 — Robustness harness and baseline fragility

> **Numbers in this report were corrected on 2026-11-28.** The missense control used
> here originally put a premature stop codon in 95.1% of its copies and changed 2.08x
> as many nucleotides as the synonymous positive. MFR, MFR − SFR and every
> missense/synonymous ratio below have been re-measured with a control that is now
> exactly size-matched and stop-free. **Finding 3 is retracted and replaced by a
> null.** SFR, CFR, DFR, macro-F1 and all of M4 are unaffected. Full account:
> `INVALIDATION_missense_recode.md`. Retracted artifacts: `results/retracted/`.

Date: 2026-11-28 · Commit `5310c7a` · Jobs 34913673 (original), 34953114 (dose response), 34954250 (corrected)
Machine-readable: `results/robustness_baseline_fixed_paired_test.json` (corrected), `results/retracted/robustness_dnabert2_card_test_RETRACTED.json` (original) · Detail: `results/CARD_ROBUSTNESS_REPORT.md`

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

Numbers below are from the **corrected** missense control (job 34954250). The first
version of this report used a `missense_recode` that put a premature stop codon in
95.1% of copies and changed 2.08x as many nucleotides as the synonymous positive, so
MFR and every missense/synonymous ratio in this report were wrong. See
`INVALIDATION_missense_recode.md`; retracted values are kept in `results/retracted/`.

| rate | value | 95% CI (ARO-clustered) | was (retracted) |
|---|---|---|---|
| SFR (synonymous) | 0.0758 | [0.0489, 0.0994] | 0.0758 (unchanged) |
| CFR (random control) | 0.0565 | [0.0470, 0.0731] | 0.0565 (unchanged) |
| MFR (missense) | **0.0597** | [0.0489, 0.0809] | ~~0.1247~~ |
| DFR frameshift | 0.0020 | [0.0010, 0.0035] | unchanged |
| DFR nonsense | 0.0026 | [0.0013, 0.0048] | unchanged |

Mean nucleotides changed at p=0.3, now reported **per condition**: synonymous 97.51,
missense 97.51, control 97.51. The original harness reported one edit size per p,
taken from the synonymous condition only, which is what let the 2.08x mismatch pass
unnoticed; `warn_on_edit_size_mismatch()` now refuses to let a >5% mismatch pass
silently, and is itself tested against the historical 2.082 ratio.

Embedding shift (‖h(variant) − h(anchor)‖, mean over valid CDS at p=0.3),
corrected after the pooling bug was found:

| condition | shift | 95% CI (ARO-clustered) | was (retracted) |
|---|---|---|---|
| synonymous | 2.000 | [1.865, 2.165] | unchanged |
| missense | **2.074** | [1.796, 2.634] | ~~2.679~~ [2.418, 3.197] |
| destructive (frameshift/nonsense) | **0.166** | [0.160, 0.175] | unchanged |

The missense CI now **overlaps** the synonymous CI. It previously did not, and that
non-overlap was the evidence for finding 3.

Key contrasts, with **paired** ARO-clustered intervals. Separate CIs on two rates
cannot settle a difference between them, so each difference is now its own per-row
column and gets a properly paired interval (same gene, seed, codon positions and
nucleotide budget on both sides):

- **MFR − SFR = −0.0161, 95% CI [−0.0454, +0.0276] — indistinguishable from zero.**
  At p=0.05 and p=0.1 it is +0.0010 [−0.0008, +0.0036] and +0.0004
  [−0.0019, +0.0039]: also zero. The retracted value was +0.0490, read as genetic-code
  sensitivity.
- **ESR missense/synonymous = 1.037**, and the paired shift difference is +0.074,
  95% CI [−0.166, +0.515] — includes zero. Retracted: 1.340 with non-overlapping CIs.
- **SFR − CFR = +0.0193** [−0.0186, +0.0489], not significant; at p=0.05 it is
  **−0.0038 [−0.0065, −0.0018]**, which *is* significant and negative — at small edit
  sizes the random control flips **more** than the protein-preserving recoding.
- **ESR destructive/synonymous = 0.083** — unchanged, and still an order of magnitude
  below the 1 the proposal wanted.

Dose response, SFR, extended by job 34953114 to cover the edit size the contaminated
control actually used:

| p | 0.05 | 0.1 | 0.3 | 0.5 | 0.6 | 0.7 |
|---|---|---|---|---|---|---|
| nt changed | 16.3 | 32.5 | 97.5 | 162.5 | 195.1 | 227.5 |
| SFR | 0.0058 | 0.0132 | 0.0758 | 0.2301 | **0.2907** | 0.3340 |

This row is what settles the invalidation without any retraining. At **195 nt** — the
size the contaminated missense actually used — *purely silent* recodings flip **29.1%,
more than double the 12.5% MFR** that was reported as evidence of protein-awareness.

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
>
> **Correction note.** "Since MFR is size-matched" was true of the design intent and
> false of the implementation until the fix in `INVALIDATION_missense_recode.md`. The
> argument here survives because it concerns DFR's ~30x mismatch, which nothing about
> the missense control affects, but it was written while asserting a property the code
> did not have.

**3. RETRACTED, and the replacement is a null. At matched edit size there is no
detectable amino-acid-specific sensitivity.**

*What this finding used to say:* "MFR is 1.6x SFR with non-overlapping CIs. So the
model does respond more to protein-changing edits than to protein-preserving ones at
matched edit size — there is something genetic-code-shaped in there." That was wrong
in sign, not merely in size.

`missense_recode` did **not** edit the same number of nucleotides as
`synonymous_recode`. It changed 203.0 nt against the positive's 97.5 (ratio 2.08), and
because `SYNONYMS` is keyed by amino acid and includes `'*'`, 95.1% of its copies
contained a premature stop codon — ~4.3 per gene. So MFR − SFR was measuring edit
magnitude and stop-codon presence, not protein consequence. The dose-response table
above shows the magnitude was the dominant term: silent edits alone reach SFR 0.2907
at 195 nt, against the 0.1247 MFR that was being credited to amino-acid awareness.

Corrected — same codon positions, same per-codon Hamming distance, zero stop codons,
verified exact on all 9,315 test pairs — the difference is **−0.0161
[−0.0454, +0.0276]**, and +0.0010 / +0.0004 at p=0.05 / p=0.1, all spanning zero.

The honest statement is a null: **DNABERT-2's flip behaviour tracks how much of the
sequence changed, not whether the protein changed.** Two caveats kept deliberately
visible. First, "not detected" is not "absent": at p=0.3 the interval spans −0.045 to
+0.028, so a real effect of roughly the size originally claimed is not excluded — only
its sign is. Second, this is one seed; the proposal specifies three and they are not
run (see Known limitations).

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

With correct pooling the ratio was reported as 1.340 with non-overlapping CIs, and the
head-versus-representation paradox did disappear — but the 1.340 itself was later
invalidated by the missense fix, so this section's conclusion now rests on the
corrected 1.037 above. Corrected, the embedding numbers say two useful things:

- **At matched edit size the representation does not distinguish the two edit kinds
  (corrected).** The first version of this bullet said missense edits displace the
  representation 34% further than synonymous ones, 2.68 vs 2.00, with non-overlapping
  CIs, as the representation-level counterpart of MFR > SFR. Both numbers were
  artifacts of the same contaminated control. Corrected, missense displaces it 2.074
  vs 2.000 — a ratio of 1.037, with the missense CI [1.796, 2.634] overlapping the
  synonymous [1.865, 2.165], and a paired difference of +0.074 [−0.166, +0.515]. The
  embedding moves the same distance whether or not the amino acid changes. This agrees
  with the corrected classification result rather than contradicting it, which is the
  one respect in which the pooling-bug correction and this correction are consistent:
  classification geometry and representation geometry keep telling the same story.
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
| DFR does not go down | MFR does not fall (anti-collapse), **and** MFR − SFR becomes significantly positive |

The third row is the substantive change, and the anti-collapse requirement the
proposal itself names ("a model that ignores its input will get a perfect SFR") is
exactly why MFR must be held rather than relaxed: SFR can always be driven to zero
by a model that stops responding, and MFR is what forbids that.

**This row was rewritten twice.** It originally read "ESR missense/synonymous rises
above its baseline of 1.340". That baseline was an artifact, and more importantly the
criterion was wrong in kind: it asked the method to *increase* a ratio that the
corrected measurement says is 1.037 and statistically indistinguishable from zero.
The criterion above instead asks the contrastive objective to **create the amino-acid
discrimination the baseline lacks** — to make MFR − SFR significantly positive where it
is currently −0.0161 [−0.0454, +0.0276]. That is the mechanism the proposal actually
claims, it is falsifiable, and it cannot be satisfied by the model simply becoming
less responsive overall because MFR is held.

One consequence of the corrected baseline worth stating plainly: an earlier draft set
M5's target as "push the missense/synonymous ESR ratio above 1". Against the retracted
1.340 that target would have been met by doing nothing; against the corrected 1.037 it
would have been met by noise, since the paired interval spans −0.166 to +0.515. This is
the third time pre-correction embedding numbers would have led to a wrong experimental
decision — after concluding the representation carried no genetic-code signal, and
after setting a success bar the baseline already cleared.

## Deviations from the proposal

1. **Added CFR (random control) and MFR (missense).** Neither was in the proposal.
   Without CFR, finding 1 is invisible; without MFR there is no size-matched
   destructive measure at all. MFR's *implementation* was wrong for most of this
   project's lifetime, which is what finding 3's retraction is about; the metric is
   sound now that the control is exactly size-matched.
2. **DFR demoted to a reported-but-unused metric**, for the reason above.
3. **ESR reported as two ratios** (destructive/synonymous and missense/synonymous)
   rather than the proposal's single destructive/synonymous ratio. The split still
   matters — the two ratios are 0.083 and 1.037, four orders of magnitude of
   difference in what the model responds to — but the reason originally given for it
   was wrong. It claimed the matched ratio of 1.340 showed genetic-code structure the
   proposal's metric would have missed. The matched ratio is 1.037 and spans zero, so
   the correct statement is that the two ratios *both* show an absence of
   protein-consequence sensitivity, for different reasons.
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
