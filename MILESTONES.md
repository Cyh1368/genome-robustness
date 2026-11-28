# Milestone index

Reproduction and extension of *Contrastive Robustness for Genome Language Models*
(`project-proposal.tex`). Each milestone has its own report at the repository root
describing method, findings, deviations from the proposal, and whether the expected
result appeared.

Backbone: DNABERT-2-117M. Task: CARD binary antibiotic-resistance classification.
MEGARes multi-class and the second backbone are scoped in as M7 / deferred.

| # | Milestone | Report | Status | Headline |
|---|---|---|---|---|
| M1 | CARD pipeline + codon variant generators | [`M1_DATA_PIPELINE_REPORT.md`](M1_DATA_PIPELINE_REPORT.md) | done | 1863/1888 test rows valid CDS (98.7%); all variant invariants hold |
| M2 | DNABERT-2 baseline fine-tuned on CARD | [`M2_DNABERT2_BASELINE_REPORT.md`](M2_DNABERT2_BASELINE_REPORT.md) | done | macro-F1 **0.9666**, MCC 0.9336 |
| M2.5 | Determinism fix + frozen canonical split | [`M2_5_FROZEN_DATASET_REPORT.md`](M2_5_FROZEN_DATASET_REPORT.md) | done | `list(set(...))` made the split nondeterministic; split frozen with SHA256 |
| M3 | Robustness harness + baseline fragility | [`M3_ROBUSTNESS_REPORT.md`](M3_ROBUSTNESS_REPORT.md) | done | SFR 0.076, MFR 0.125, **MFR−SFR +0.049**; DFR shown to be confounded |
| M4 | Minimum flip distance | [`M4_FLIP_DISTANCE_REPORT.md`](M4_FLIP_DISTANCE_REPORT.md) | done | **20.5% flip within 12 synonymous edits** vs 0.75% for random edits |
| M5 | Contrastive fine-tuning (InfoNCE + CE) | `M5_CONTRASTIVE_REPORT.md` | running | — |
| M6 | Hard-positive mining | `M6_HARD_POSITIVES_REPORT.md` | running | — |
| M7 | Nucleotide Transformer v2 baseline | `M7_NT_BASELINE_REPORT.md` | queued | — |

## Order of work, and one correction to the plan

The request was to do M4 and M5, then M6 and M7 "which are independent of M4/M5".
M7 is independent. **M6 is not**: hard-positive mining needs M4's search machinery
to be worth doing at all, and it needs M5's contrastive trainer as the thing to
train on the mined data. The dependency is M4 → M6 and M5 → M6, so the order here is
M4 → M5 → M6 → M7. M6's whole purpose is the comparison the proposal asks for —
mined positives versus random positives — which requires the random-positives arm
from M5 to exist first.

## Contamination controls

The proposal plans four model configurations, and the danger is that a configuration
gets selected on test performance. Rules actually enforced in code, not just stated:

- **Mining and hyperparameter selection touch `train`/`dev` only.**
  `mine_hard_positives.py` rejects `--split test` outright.
  `sweep_card_contrastive.sbatch` passes `--no_test_eval` to every run, so `test.csv`
  is never opened by the selection job; selection is on `dev_loss`.
- **Each model reads `test.csv` once.** `run_card_contrastive.sbatch` is the only M5
  job that opens it, and only for the dev-selected configuration.
- **Separate output directories and result filenames per model.** M7's artifacts are
  all `nt`-prefixed so a second backbone cannot overwrite a DNABERT-2 number.
- **Checksum gate.** Every GPU job starts with `freeze_dataset.py verify` and dies in
  seconds if the split drifted, rather than after 20 minutes of compute.

## Corrections made during the rebuild

Both of these changed a published number, and both were invisible to the code that
produced it. Details in `history.md`.

1. **Dataset nondeterminism (M2.5).** `list(set(controls))` made split membership
   depend on CPython's randomised string hash. A 1.0-point difference in a published
   macro-F1 was entirely this. Fixed with `sorted()`; frozen split pinned by SHA256.
2. **Embedding pooling (during M6 prep).** `out.hidden_states[-1]` was read as "last
   layer", but DNABERT-2's custom model returns a single `(B, L, H)` tensor, so
   `[-1]` selected the last *sequence in the batch*. Pooled embeddings moved ~3.9 on
   vectors of norm ~4.4 depending on their padding partner. This invalidated M3's
   embedding-shift metric and M5's InfoNCE term; flip rates and macro-F1 were
   verified unaffected (logits agree to 1e-6). Caught only because two independent
   scripts computed the same quantity and the numbers were compared: 18x apart.

## Environment

Rebuild from a bare clone: see `REPRODUCE.md`. Load-bearing pins in
`requirements.txt` (`setuptools<81`, `pyarrow==14.0.2`, `numpy==1.24.4`,
`transformers==4.29.2`); DNABERT_2 cloned from `MAGICS-LAB/DNABERT_2` at `f25bed9`
and patched by `scripts/patch_dnabert2_attention.sh`.
