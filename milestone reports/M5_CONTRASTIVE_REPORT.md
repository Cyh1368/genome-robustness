# M5 — Contrastive fine-tuning (InfoNCE + cross-entropy)

> **This milestone's negatives were contaminated and the model has been retrained.**
> The InfoNCE negative was `missense_recode`, which put a premature stop codon in ~95%
> of copies at 2.08x the positive's edit size — so the contrastive term was partly
> teaching the model to *detect stop codons*, not to respect protein consequence.
> Finding 5 ("ESR doubles to 2.68, the largest effect in the project") is retracted on
> exactly that point. Numbers below are from the contaminated run and are being
> replaced; see `INVALIDATION_missense_recode.md` and `results/retracted/`.

Date: 2026-11-28 · Sweep jobs 34921782 (contaminated), 34953658 (corrected) ·
Final jobs 34925349 (contaminated), 34956649 (corrected)
Code: `scripts/train_contrastive.py`, `scripts/sweep_card_contrastive.sbatch`,
`scripts/run_card_contrastive.sbatch` ·
Comparison: `results/arm_comparison_fixed.json` (corrected),
`results/retracted/arm_comparison_RETRACTED.json` (original)

## What the proposal asked for

> Nov 10 — Contrastive objective implemented; train with random positives.
> L = L_cls + λ·L_con, with L_con the InfoNCE loss asking the anchor to pick its
> synonymous positive out of a lineup containing the destructive variant and the
> other B−1 batch genes. λ selected by cross-validation.

## Method

`scripts/train_contrastive.py`, a fork of the vendored `DNABERT_2/finetune/train.py`
kept in-repo because the clone is pinned and gitignored.

For each training gene: anchor *x*, positive *x⁺* = `synonymous_recode(x, p)`,
negative *x⁻* = `missense_recode(x, p)` at the same codon positions under the same
seed. One forward pass over the stacked 3B batch; hidden states are reused for the
contrastive term, so the objective costs one pass rather than two.

InfoNCE lineup for anchor *b*: its own positive, every negative in the batch
(including its own destructive counterpart), and the other anchors. The anchor
itself is masked out of its own lineup — it would trivially win and flatten the
loss. Rows that are not valid CDS are masked out of L_con rather than dropped, so
the classifier still sees them (8637 / 8802 = 98.1% of train rows contribute).

Embedding is the attention-masked mean of the last hidden layer, not
`pooler_output` (which is randomly initialised in this masked-LM checkpoint).

**Selection protocol.** `sweep_card_contrastive.sbatch` runs 6 configurations, every
one with `--no_test_eval`, so `test.csv` is never opened by the selection job.
Selection is on `dev_loss`. Selection is reported on **dev loss**, and the
classification loss alone is what eval batches return, so the number is comparable
across λ — otherwise a larger λ would look worse purely because its penalty term is
bigger.

## λ / p sweep (dev only, test never read)

| configuration | dev_loss | emb_std | mean_cos |
|---|---|---|---|
| λ=1.0, p=0.5 | **0.12838** | 0.1326 | 0.0104 |
| λ=1.0, p=0.3 | 0.12911 | 0.1194 | 0.0123 |
| λ=0.5, p=0.3 | 0.13057 | 0.1165 | 0.0108 |
| λ=2.0, p=0.3 | 0.13795 | 0.1251 | 0.0111 |
| λ=1.0, p=0.1 | 0.13876 | 0.1098 | 0.0080 |
| **λ=0.0, p=0.3** (matched control) | 0.15763 | — | — |

Two things worth noting before looking at any test number:

- **All five contrastive arms beat the matched control**, and the control is the
  same code path with the contrastive term switched off. The gap (0.128–0.139 vs
  0.158) is larger than the spread among contrastive settings, so the effect is
  attributable to the objective rather than to the trainer.
- **λ=2.0 is worse than λ=1.0.** More contrastive weight is not monotonically
  better, which is what one would expect if the classification and representation
  objectives genuinely trade off. The proposal's "select λ by cross-validation" was
  the right instinct.

## Results — selected configuration λ=1.0, p=0.5, τ=0.1

The corrected sweep re-selected the **same** configuration (λ=1.0, p=0.5), and every
λ>0 still beats λ=0 on dev loss, so the hyperparameter choice was not an artifact of the
contaminated negatives. The ranking shuffled internally (λ=2.0/p=0.3 moved above
λ=1.0/p=0.3), and all dev losses rose slightly — expected, since separating a
stop-codon-bearing negative is easier than separating a clean missense one.

Capability on unedited sequences (test, 1888 rows):

| metric | baseline (M2) | contrastive (corrected) | was (retracted) |
|---|---|---|---|
| macro-F1 | 0.9666 | 0.9650 | ~~0.9698~~ |
| MCC | 0.9336 | 0.9304 | ~~0.9398~~ |
| loss | 0.1351 | **0.1061** | 0.1102 |

The retracted run reported macro-F1 *improving* by 0.3 points. Corrected, it falls by
0.16 — still comfortably inside the "within 2 points" criterion, but the direction was
an artifact. Training loss also improved, so this is not underfitting.

Robustness (test, p=0.3), with **paired** cluster bootstrap CIs from
`scripts/compare_arms.py`. Edit size is 97.51 nt for all three conditions in both models:

| metric | baseline | contrastive | paired diff | 95% CI | verdict | was (retracted) |
|---|---|---|---|---|---|---|
| SFR p=0.3 | 0.0758 | **0.0363** | −0.0395 | [−0.0565, −0.0140] | **improved** | 0.0383, improved |
| SFR p=0.1 | 0.0132 | 0.0125 | −0.0008 | [−0.0041, +0.0031] | no change | — |
| SFR p=0.05 | 0.0058 | 0.0092 | +0.0034 | [+0.0004, +0.0074] | **worse** | — |
| MFR p=0.3 | 0.0597 | **0.0920** | +0.0323 | [+0.0105, +0.0590] | **improved** | ~~0.1210, no change~~ |
| CFR (control) | 0.0565 | 0.0614 | +0.0049 | [−0.0117, +0.0238] | no change | 0.0475 |
| DFR | 0.0023 | 0.0027 | +0.0004 | [−0.0015, +0.0023] | no change | 0.0035 |
| **MFR − SFR** | −0.0161 | **+0.0557** | **+0.0718** | **[+0.0408, +0.1101]** | **established** | ~~+0.0490→+0.0827, not established~~ |
| SFR − CFR | +0.0193 | −0.0251 | −0.0444 | [−0.0751, −0.0169] | **improved** | — |
| ESR missense/syn | 1.037 | **2.335** | — | — | more than doubled | ~~1.340 → 2.680~~ |
| flip within 12 edits | 0.2050 | 0.1900 | −0.0150 | [−0.0495, +0.0105] | no change | — |

Collapse guard at end of training: `emb_std = 0.1306`, `mean_cos = 0.0092` (baseline
comparison: the retracted run reported 0.1315 / 0.0103 — the representation did not
collapse under either control).

## Findings

**1. SFR at the trained edit scale falls by about half, and this survives the
control correction essentially unchanged.** 0.0758 → 0.0363, paired difference −0.0395
[−0.0565, −0.0140] — a ~52% relative reduction. Worth stating explicitly because it is
the one headline that did not depend on the broken control: SFR is computed from
synonymous recodings only, which were always correct, so the retraining moved this
number from 0.0383 to 0.0363 — well inside its own interval. The proposal's "SFR drops
by at least 10 points" remains unreachable (the baseline is only 7.6 points to begin
with), but a halving is a substantive version of what that criterion was reaching for.

**2. The gain is scale-specific, and corrected it is worse than that — small edits get
significantly *less* robust.** SFR at p=0.1 is unchanged (−0.0008, CI [−0.0041,
+0.0031]), and at p=0.05 the arm is **significantly worse than the baseline**:
+0.0034 [+0.0004, +0.0074]. The retracted run had this as a non-significant drift
(+0.0041, CI [−0.0004, +0.0080]); with clean negatives the regression clears zero. The
model learned invariance at the edit budget it was trained on (p=0.5) at the cost of
slightly worse behaviour an order of magnitude away, not a scale-free invariance.
Anyone deploying this should expect the benefit only near the training scale. This is
the result a single-p evaluation would have missed, and it argues the proposal's
decision to sweep p was right.

**3. MFR − SFR becomes significantly positive — the intended headline, which the
contaminated control could not support and the clean one can.** The baseline is
−0.0161 [−0.0454, +0.0276]: at matched edit size, DNABERT-2 does not distinguish
protein-changing from protein-preserving edits. After contrastive training it is
**+0.0557**, a paired difference of **+0.0718 [+0.0408, +0.1101]**, CI excluding zero.

This is the opposite verdict from the retracted version of this finding, which said the
widening was "not statistically established" because its CI was [−0.0173, +0.0688].
That is worth pausing on: the contaminated control made the *baseline* look like it
already had the property (MFR − SFR = +0.0490), so the method could only appear to
increase an already-positive quantity by a small, undetectable amount. With the baseline
corrected to a genuine null, the same method now shows a large, detectable effect.
Fixing the control did not shrink this finding — it created it. What the method does is
therefore not "sharpen existing genetic-code sensitivity" but **induce it**.

**4. Sensitivity to protein-changing edits was not merely preserved — it rose
significantly.** MFR moved +0.0323 [+0.0105, +0.0590]. The retracted run reported MFR
falling by 0.0038 with a CI wide enough to hide a 4-point loss, and this milestone had
to settle for "no loss detected". Under the corrected control the anti-collapse
requirement is met directly rather than by absence of evidence: the model becomes
*more* likely to change its mind when the protein changes and *less* likely when it
does not. `mean_cos = 0.0092` and `emb_std = 0.1306` confirm the embeddings did not
collapse into each other to produce that.

**5. RETRACTED — "the largest effect in the project" was stop-codon detection.**
This finding read: "ESR missense/synonymous went 1.340 → 2.680 — the relative
displacement of protein-changing versus protein-preserving edits doubled. This is the
largest effect in the project... It says the contrastive term did exactly what it was
designed to do to the geometry."

Both ends of that ratio were computed against the contaminated control, and the
contrastive model was *trained* on it. The negative it was pushed away from was a
sequence containing ~4 premature stop codons. A contrastive loss can satisfy that
objective by learning "sequences with premature stops are far from sequences without",
which produces exactly the large missense displacement reported and has nothing to do
with the genetic code. The interpretation was not merely unsupported — the experimental
design made the predicted artefact almost inevitable, and the result was reported as
confirmation of the mechanism instead of as suspicion of the control.

The corrected baseline ESR is 1.037 with a paired shift difference spanning zero, so
there was no 1.340 to double in the first place. Corrected, the arm reaches **2.335**
from that honest 1.037 — so the *magnitude* of the geometric effect was roughly right
(2.68 vs 2.34) while its *interpretation* was not: it was measured on the same
stop-codon-bearing negatives the model was trained to avoid. Read alongside finding 3,
the geometry and the classification now agree for the first time — MFR − SFR is
significantly positive and the embedding displacement ratio is more than doubled —
which is the consistency the retracted version only appeared to have.

**6. RESOLVED — the gain is specific to protein-preserving edits.** This finding used to
read "the specificity question is unresolved", because CFR fell by 0.0090 with a CI that
included zero, leaving open whether the model had learned anything about synonymy or had
just become sluggish. Corrected, CFR does **not** move (+0.0049, CI [−0.0117, +0.0238])
while SFR falls significantly, so the difference between them does: SFR − CFR goes from
+0.0193 to **−0.0251**, a paired change of −0.0444 [−0.0751, −0.0169].

After contrastive training the model is significantly **more** robust to a synonymous
recoding than to a random substitution of exactly the same size. The baseline shows the
opposite ordering. That is the specificity result this milestone wanted and could not
establish, and it is only meaningful because CFR, SFR and MFR now change identical
numbers of nucleotides — 97.51 each.
So part of the SFR gain is plausibly generic edit tolerance rather than learned
synonymy invariance. SFR's change is significant and CFR's is not, which is
suggestive, but a formal specificity test would need a paired SFR-vs-CFR difference
test with adequate power. Flagged as open.

## Why paired

Every arm was evaluated on the same frozen split with variants seeded from
(seed, row index, p) and never from the model, so all arms saw bit-identical
recodings of bit-identical genes. The runs are paired observations.

This changed a conclusion. Per-arm cluster CIs give baseline SFR [0.0489, 0.0994]
and contrastive [0.0272, 0.0503] — they overlap slightly, so the naive
"do the intervals overlap" test must answer *inconclusive*. The paired interval on
the difference is [−0.0525, −0.0156]: clearly negative. The dominant variance term
in each arm's SFR is *which genes happen to be fragile*, which is shared between
arms and cancels in the difference. Bootstrapping still clusters on ARO/genome group.

`eval_robustness.py` now writes `per_row` and `per_row_groups` for exactly this.

## Verdict against the restated criterion

| criterion | result (corrected) | was (retracted) |
|---|---|---|
| SFR drops significantly | **met** at p=0.3 (−0.0395 [−0.0565, −0.0140]); **failed in the wrong direction** at p=0.05, where the arm is significantly *worse* (+0.0034 [+0.0004, +0.0074]) | met at p=0.3, not met at p=0.05/0.1 |
| macro-F1 within 2 points | **met** — 0.9650, i.e. −0.16 points | met, +0.3 |
| MFR does not fall | **met and exceeded** — MFR rises significantly, +0.0323 [+0.0105, +0.0590] | "no loss detected", CI wide enough to hide a 4-point drop |
| ESR rises above 1.340 | criterion **withdrawn** — 1.340 was an artifact, and it asked the model to increase a ratio that is indistinguishable from zero. For reference the arm reaches 2.335 from an honest baseline of 1.037 | "partly met", ESR 2.680 |
| **MFR − SFR becomes significantly positive** (the replacement criterion, set in `M3_ROBUSTNESS_REPORT.md`) | **met** — +0.0557, paired Δ +0.0718 [+0.0408, +0.1101], against a baseline of −0.0161 [−0.0454, +0.0276] | not established, CI [−0.0173, +0.0688] |
| CFR does not improve (specificity) | **met** — CFR unchanged (+0.0049, CI includes 0) while SFR falls, so SFR − CFR shifts significantly to −0.0251 | unresolved |

Four of the five live criteria are met, including the one that was the project's
intended headline. The failure is real and specific: robustness at edit scales far from
the training scale gets slightly worse, not better.

## Deviations from the proposal

1. **Negative is a missense recoding, not a frameshift or nonsense edit.** The
   proposal specifies frameshift/truncation. Those are 1–3 nucleotide edits against
   the positive's ~98, so as a negative they teach the model to detect edit *size*
   rather than protein consequence — the same confound that made DFR and the
   proposal's ESR unusable in M3. `missense_recode` edits the same codon positions
   under the same seed, so the pair differs only in amino-acid outcome. Frameshift
   and nonsense remain what M3 *evaluates*.
2. **No LoRA**, despite the proposal's "LoRA will be needed to fit compute budget".
   Full fine-tuning of 117M parameters takes ~8 minutes on one H100; LoRA would add a
   hyperparameter and a confound for no benefit. Flag works (`--use_lora`).
3. **Variants generated once at dataset construction**, not resampled per epoch.
   Cheaper and makes runs comparable; a limitation, since fresh draws would be a mild
   regulariser.
4. **fp32 weights with autocast**, not an fp16 model — DNABERT-2's RoPE path builds
   fp32 tensors and dies on a Half matmul.
5. **`remove_unused_columns=False` forced.** The Trainer default inspects the model
   forward signature and silently deletes `a_ids`/`p_ids`/`n_ids`/`con_mask` before
   the collator sees them.

## Reproduce

```bash
sbatch --wait scripts/sweep_card_contrastive.sbatch      # dev-only selection
sbatch --wait scripts/run_card_contrastive.sbatch        # test read once, here
python scripts/compare_arms.py \
  --baseline results/robustness_dnabert2_card_test.json \
  --arm contrastive=results/robustness_contrastive_card_test.json \
  --out results/arm_comparison.json
```

## Known limitations

- Single seed. The proposal specifies three; the seed replicates are not done, and
  finding 3 in particular needs them before the point estimate can be trusted.
- τ was not swept (fixed 0.1). Given finding 5, τ is the most likely place to find
  more.
- The gain's scale-specificity (finding 2) is reported from three p values.
- Specificity against the random control is unresolved (finding 6).
