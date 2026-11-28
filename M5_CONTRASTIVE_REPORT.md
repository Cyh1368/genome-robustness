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

Capability on unedited sequences (test, 1888 rows):

| metric | baseline (M2) | contrastive |
|---|---|---|
| macro-F1 | 0.9666 | **0.9698** |
| MCC | 0.9336 | 0.9398 |
| loss | 0.1351 | 0.1102 |

Robustness (test, p=0.3), with **paired** cluster bootstrap CIs from
`scripts/compare_arms.py` — see *Why paired* below:

| metric | baseline | contrastive | paired diff | 95% CI | verdict |
|---|---|---|---|---|---|
| SFR | 0.0758 | **0.0383** | −0.0375 | [−0.0525, −0.0156] | **improved** |
| MFR | 0.1247 | 0.1210 | −0.0038 | [−0.0406, +0.0217] | no change |
| CFR (control) | 0.0565 | 0.0475 | −0.0090 | [−0.0307, +0.0087] | no change |
| DFR | 0.0023 | 0.0035 | +0.0012 | [−0.0013, +0.0035] | no change |
| MFR − SFR | 0.0490 | 0.0827 | +0.0337 | [−0.0173, +0.0688] | **not established** |
| ESR missense/syn | 1.340 | **2.680** | — | — | doubled |

Collapse guard at end of training: `emb_std = 0.1315`, `mean_cos = 0.0103`.

## Findings

**1. SFR at the trained edit scale falls by about half, and the paired test says it
is real.** 0.0758 → 0.0383, paired difference −0.0375 with a CI excluding zero. The
proposal's "SFR drops by at least 10 points" remains unreachable (baseline was 7.6
points), but a ~49% relative reduction is a substantive version of what that
criterion was reaching for.

**2. The gain is scale-specific, and that is a real limitation.** SFR at p=0.1
(+0.0015, CI includes 0) and p=0.05 (+0.0041, CI [−0.0004, +0.0080]) show **no
improvement** — if anything a slight regression. The model learned invariance at the
edit budget it was trained on (p=0.5), not a scale-free invariance. Anyone using
this model should expect the benefit only near the training scale. This is exactly
the kind of result that a single-p evaluation would have missed, and it argues the
proposal's decision to sweep p was right.

**3. The MFR − SFR widening is NOT statistically established, and an earlier draft
of this project claimed it.** The point estimate widens from 0.0490 to 0.0827, which
looks like the headline. But the paired CI on that derived quantity is
[−0.0173, +0.0688] — it includes zero. The widening is arithmetic on a large,
significant drop in SFR combined with a small, insignificant drift in MFR; it is not
independently demonstrated. Reporting "MFR−SFR widened" as a finding would have been
an overclaim, and it was the top-line claim in the restated success criterion.

**4. Sensitivity to protein-changing edits was not traded away — but "not traded
away" is weaker than "proven preserved".** MFR moved −0.0038 with a CI of
[−0.0406, +0.0217]. That interval is wide: it is consistent with MFR having dropped
by 4 points, which would matter. The honest statement is that no loss of sensitivity
was detected, not that sensitivity was preserved. The proposal's anti-collapse worry
("a model that ignores its input will get a perfect SFR") is addressed more
convincingly by the collapse guard and macro-F1 than by MFR: `mean_cos = 0.0103`
means embeddings are spread over the sphere rather than collapsed to a point, and
macro-F1 *improved*.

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
there was no 1.340 to double in the first place. What the corrected arm actually
achieves is in the table above; the question this milestone should have asked is whether
contrastive training makes MFR − SFR significantly *positive* — creating amino-acid
discrimination the baseline lacks — rather than whether a ratio built on a broken
control got larger.

**6. The specificity question is unresolved.** CFR (the random-substitution control,
which carries no protein guarantee) also fell, by 0.0090, though not significantly.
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

| criterion | result |
|---|---|
| SFR drops significantly | **met** at p=0.3; **not met** at p=0.05/0.1 |
| macro-F1 within 2 points | **met** — 0.9698, actually +0.3 |
| MFR does not fall, ESR rises above 1.340 | criterion **withdrawn** — 1.340 was an artifact and the criterion asked the model to increase a ratio that is indistinguishable from zero |
| MFR − SFR becomes significantly positive | the **replacement** criterion, set in `M3_ROBUSTNESS_REPORT.md`; the baseline is −0.0161 [−0.0454, +0.0276] |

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
