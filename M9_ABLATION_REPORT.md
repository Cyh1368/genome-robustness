# M9 — Ablation: does the destructive negative do the work?

## The question

The proposal lists "removing the destructive negatives entirely" among its ablations. The
InfoNCE candidate set contains, per anchor, the anchor itself, a synonymous recoding
(positive) and a missense recoding (negative). If the method's benefit comes from the
genetic-code structure of that set — anchor and synonymous copy together, protein-changing
copy apart — then deleting the protein-changing copy should destroy the benefit. If the
benefit is just "contrastive training makes embeddings smoother", it should survive.

## Implementation

`--use_destructive_negatives False` drops the missense block from the candidate set; the
positive stays. The flag lives on `ContrastiveTrainingArguments`, is threaded through
`ContrastiveTrainer.__init__` into `compute_loss`, and `NO_DESTRUCTIVE_NEGATIVES=1` in the
launch script appends `_nodestructive` to `NAME` — which matters, because the output
directory is derived from `NAME` and nothing else, and an earlier arm silently overwrote a
published model for exactly this reason.

The decisive test is in `scripts/test_eval_metrics.py`: it perturbs **only** the negative
block and asserts the loss moves when the flag is on and is **bit-identical** when it is off.
A test that merely checked the flag's value would pass even if the loss ignored it.

Argument parsing was dry-run before spending a GPU slot, because `HfArgumentParser` bool
fields are a place a `False` string can arrive as a truthy non-empty string. It parses to a
real `bool`, defaults `True`, and honours `False`.

## Result: the destructive negative is doing the discriminating

All three conditions change exactly 97.51 nucleotides at p=0.3, so every comparison below is
size-matched.

| metric | baseline | **no destructive neg** | contrastive (published) |
|---|---|---|---|
| SFR p=0.3 | 0.0758 | **0.0304** | 0.0363 |
| CFR p=0.3 (control) | 0.0565 | 0.0353 | 0.0614 |
| MFR p=0.3 | 0.0597 | 0.0419 | **0.0920** |
| **MFR − SFR** | −0.0161 | **+0.0115** | **+0.0557** |
| ESR missense/synonymous | 1.037 | 1.321 | **2.335** |
| DFR combined | 0.0023 | 0.0016 | 0.0027 |
| macro-F1 | 0.9667 | **0.9699** | 0.9651 |

Paired against the baseline, the ablated arm's `MFR − SFR` moves **+0.0276 with CI
[−0.0044, +0.0534]** — not significant. Against the published contrastive arm directly, the
more apt comparison for an ablation:

| metric | contrastive | no destructive neg | paired difference |
|---|---|---|---|
| **MFR − SFR** | 0.0557 | 0.0115 | **−0.0442 [−0.0638, −0.0292]** |
| MFR p=0.3 | 0.0920 | 0.0419 | −0.0501 [−0.0727, −0.0329] |
| CFR p=0.3 | 0.0614 | 0.0353 | −0.0261 [−0.0388, −0.0166] |
| SFR p=0.3 | 0.0363 | 0.0304 | −0.0059 [−0.0111, −0.0007] |

Removing the protein-changing negatives costs **0.044 of the 0.072 discrimination the
contrastive arm gained — a 61% loss, with an interval that excludes zero.**

## The trap this ablation exposes

Look at the first table again through the eyes of someone who only measures accuracy and
silent-mutation robustness. The ablated arm has the **best SFR of any model in the project**
(0.0304) and the **best macro-F1** (0.9699, better than the baseline). By those two metrics it
is the best model here.

What it did to get there is become uniformly more rigid: SFR, CFR *and* MFR all fall
significantly. Everything flips less. That is not the model learning which changes matter; it
is the model moving away from the decision boundary in every direction, including the
directions where it should stay close.

`MFR − SFR` is the metric that separates the two, and this ablation is the argument for it.
Had the project reported SFR and accuracy — which is what the proposal's success criterion
named — it would have crowned the ablated arm and attributed its rigidity to the mechanism
the ablation removes.

## Reading

The gain is **not** contrastive training in general. It is specifically the presence of
protein-changing recodings in the negative set. Without them, InfoNCE still improves
robustness and accuracy, and still fails to produce discrimination. That is the closest thing
in this project to a mechanistic attribution rather than a before/after observation, and it
is the one result that would have been inverted by reporting the wrong metric.

## Reproducing

```sh
NO_DESTRUCTIVE_NEGATIVES=1 sbatch scripts/run_card_contrastive.sbatch
# then eval_card_robustness.sbatch with MODEL_PATH pointing at outputs/*_nodestructive
python scripts/compare_arms.py \
  --baseline results/robustness_contrastive_fixed_test.json \
  --arm nodestructive=results/robustness_nodestructive_test.json \
  --out results/ablation_vs_contrastive.json
```

## Caveats

- Single seed (42). M8 showed seed spread is large enough to matter for the baseline; an
  ablation replicate would be the natural next job.
- The ablated arm still has a positive point estimate (+0.0115) and a much higher ESR than the
  baseline (1.321 vs 1.037), so "destroys the discrimination" overstates it. "Removes about
  three fifths of it, significantly" is right.
- The positive block is unchanged, so this is not an ablation of "having negatives" — it is an
  ablation of *what the negatives are*. An arm with random non-synonymous-but-stop-free
  perturbations, or with shuffled labels, would separate "any hard example" from "specifically
  a protein-changing edit at the same codon positions" and was not run.
