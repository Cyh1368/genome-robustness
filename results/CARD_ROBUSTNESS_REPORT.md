# Milestone M3 — baseline fragility on CARD

DNABERT-2-117M fine-tuned on the frozen CARD binary task, evaluated on the
frozen test split. Everything below is reproducible with
`scripts/eval_card_robustness.sbatch`; the model is the re-baseline trained on
`data/frozen/card_amr_binary_v1` (job 34913152, macro-F1 0.9666) and the numbers
come from job 34913673.

## Headline

**The baseline does not use the genetic code.** At matched codon positions and
matched edit size, a recoding that changes the amino acid moves the model's
pooled representation *no more* than one that preserves it (ratio 0.98), and the
prediction flips only ~5 points more often. The model behaves like a sequence
composition detector, not a coding-sequence-aware model.

That is a different failure from the one the proposal predicted.

## Setup

| | |
| --- | --- |
| Split | `data/frozen/card_amr_binary_v1/test.csv`, sha256 verified before the run |
| Rows | 1,888; **1,863 valid CDS (98.7%)** — the flip-rate denominator |
| Variants per sequence | 5 per condition |
| Seed | 0 |
| CIs | 2,000-resample bootstrap clustered on ARO term (941 families) / source genome |
| Inference | fp32 weights + AMP autocast, matching training |

Three edits at each recoding fraction `p`, all touching the **same codon
positions** when generated from the same seed:

| Condition | What it does | Protein |
| --- | --- | --- |
| **SFR** `synonymous_recode` | swaps `p` of the recodable codons for synonyms | preserved |
| **MFR** `missense_recode` | swaps the same codons for codons of a **different** amino acid | changed |
| **CFR** `random_substitute` | same number of nucleotide changes at random positions | uncontrolled |

## Results

| Condition | p=0.05 (16 nt) | p=0.1 (33 nt) | p=0.3 (98 nt) |
| --- | ---: | ---: | ---: |
| SFR — protein preserved | 0.0058 | 0.0132 | 0.0758 |
| CFR — random, same size | 0.0096 | 0.0141 | 0.0565 |
| **MFR — protein changed, same size** | 0.0102 | 0.0200 | **0.1247** |
| **MFR − SFR** | +0.0044 | +0.0068 | **+0.0490** |

95% CIs at p=0.3: SFR [0.0489, 0.0994], CFR [0.0470, 0.0731], MFR [0.1132, 0.1421].

Embedding shift (mean L2 distance of attention-masked mean-pooled last-layer
embeddings from the anchor, at p=0.3):

| | |
| --- | ---: |
| synonymous | 4.834 [4.662, 5.164] |
| missense | 4.732 [4.590, 4.951] |
| **missense / synonymous** | **0.979** |
| frameshift+nonsense / synonymous | 1.060 |

By label, at p=0.3:

| | n valid | SFR | MFR | MFR − SFR |
| --- | ---: | ---: | ---: | ---: |
| CARD positives | 922 | 0.0508 | 0.1443 | **+0.0935** |
| controls | 941 | 0.1003 | 0.1056 | +0.0053 |

## What this means

**The representation is blind to coding structure.** The missense/synonymous
embedding-shift ratio is 0.979 — statistically indistinguishable from 1, and if
anything slightly *below* it. Two edits that touch the same codons and change the
same number of nucleotides produce representations that are the same distance
apart whether the protein survives or not. Whatever the model learned, it is not
the genetic code.

**There is a weak signal at the decision boundary, and it lives on resistance
genes.** MFR exceeds SFR by 4.9 points overall, and the CIs barely overlap, so
the effect is real but small. Split by class it is concentrated entirely on the
CARD positives (+9.4 points) and absent from the controls (+0.5). The model has
learned something specific to resistance genes, but not the synonymous /
nonsynonymous distinction in general.

**CFR is not a clean control and should not be read as one.** CFR (5.65%) came
out *below* SFR (7.58%), which looks paradoxical. It is an artifact of the
generator: `random_substitute` changes one nucleotide per site, and a random
single-nucleotide change has a good chance of being synonymous, so CFR mixes
harmless and harmful edits. `missense_recode` is the correct destructive control
and is what the conclusions above rest on.

## A methodological trap: DFR as originally defined is confounded

The proposal defines the destructive flip rate on frameshift and nonsense
variants. Measured that way DFR = 0.23% [0.12%, 0.40%], which looks like
dramatic blindness. It is not, or not only.

A frameshift deletes **one** nucleotide and a nonsense edit changes **three**,
while a synonymous recoding at p=0.3 changes **98**. Comparing a 0.23% flip rate
against a 7.6% flip rate is comparing a ~30× difference in edit size, not a
difference in biological consequence. A model that merely tracks edit magnitude
would produce exactly this pattern for reasons unrelated to the genetic code.

`missense_recode` was added to fix this: same codons, same size, only the amino
acid outcome differs. **Report MFR − SFR, not DFR vs SFR.** DFR is still worth
logging as a sanity check that the destructive edits do not crash the pipeline,
but it is not evidence on its own.

## The proposal's success criterion needs restating

The proposal says the project succeeds if "SFR drops by at least 10 points from
baseline, macro-F1 stays within 2 points, and DFR does not go down."

Baseline SFR is 7.6% at its largest and 0.6% at its smallest. **A 10-point drop
is arithmetically impossible**, and chasing it would reward a model that stops
responding to input. The criterion should be restated in terms of the two
quantities that actually separate a coding-aware model from a composition
detector:

- **MFR − SFR should widen** (baseline +4.9 points at p=0.3). A contrastive
  objective that works pushes harmless edits together and protein-changing ones
  apart, which shows up here first.
- **missense/synonymous embedding shift ratio should rise above 1** (baseline
  0.979). This is the direct measure of the thing the contrastive loss targets.
- macro-F1 within 2 points, unchanged, as the guard against collapse.

## Reproduce

```bash
sbatch --wait scripts/run_card_dnabert2.sbatch          # re-baseline on the frozen split
sbatch --wait scripts/build_split_metadata.sbatch       # ARO / genome sidecars
sbatch --wait scripts/eval_card_robustness.sbatch       # this report
python scripts/test_eval_metrics.py                     # metric-math unit tests
```

Raw output: `results/robustness_dnabert2_card_test.json`,
`results/CARD_ROBUSTNESS_EVAL_34913673.txt`.

## Limitations

- One seed. Flip rates are stochastic through the variant generator; the seed is
  fixed at 0 and the bootstrap CIs cover variant sampling *and* gene sampling,
  but not training-seed variance. M9 adds seeds.
- `p` is a fraction of *recodable* codons, so the three conditions are matched in
  codon positions but not exactly in nucleotides (a synonymous swap may touch 1
  or 2 positions of a codon). Mean nucleotide edit sizes are reported so the
  residual mismatch is visible.
- The embedding is the attention-masked mean of the last hidden layer. The
  proposal's integrated-gradients analysis may localize the blindness better
  than a pooled norm does.
- Binary task. "Flip" means resistance vs non-resistance; a multi-class
  formulation would give flip rates a different and arguably more meaningful
  denominator.
