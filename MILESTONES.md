# Milestone index

Reproduction and extension of *Contrastive Robustness for Genome Language Models*
(`project-proposal.tex`). Each milestone has its own report at the repository root
describing method, findings, deviations from the proposal, and whether the expected
result appeared.

Backbone: DNABERT-2-117M. Task: CARD binary antibiotic-resistance classification.
MEGARes multi-class and the second backbone are scoped in as M7 / deferred.

> **Corrected 2026-11-28.** The `missense_recode` control used by M3/M5/M6/M7 was
> introducing premature stop codons into 95% of its copies at 2.08x the synonymous edit
> size. M3 and M7 have been re-evaluated and M5 and M6 retrained; every number in this
> index reflects the corrected control. `INVALIDATION_missense_recode.md` is the full
> account, and `results/retracted/` keeps the original artifacts.
>
> The correction did not shrink the project's result, it inverted and then strengthened
> it. The baseline turned out to have **no** amino-acid discrimination at matched edit
> size (not the weak-but-positive signal originally reported) — which is why contrastive
> training, retrained on clean negatives, can now be shown to **create** it, with a
> paired CI excluding zero. The claim that did not survive is hard-positive mining: its
> one significant advantage disappeared.

| # | Milestone | Report | Status | Headline |
|---|---|---|---|---|
| M1 | CARD pipeline + codon variant generators | [`M1_DATA_PIPELINE_REPORT.md`](M1_DATA_PIPELINE_REPORT.md) | done | 1863/1888 test rows valid CDS (98.7%); all variant invariants hold |
| M2 | DNABERT-2 baseline fine-tuned on CARD | [`M2_DNABERT2_BASELINE_REPORT.md`](M2_DNABERT2_BASELINE_REPORT.md) | done | macro-F1 **0.9666**, MCC 0.9336 |
| M2.5 | Determinism fix + frozen canonical split | [`M2_5_FROZEN_DATASET_REPORT.md`](M2_5_FROZEN_DATASET_REPORT.md) | done | `list(set(...))` made the split nondeterministic; frozen with SHA256 |
| M3 | Robustness harness + baseline fragility | [`M3_ROBUSTNESS_REPORT.md`](M3_ROBUSTNESS_REPORT.md) | done, **corrected** | SFR 0.076, MFR 0.060, MFR−SFR **−0.016 [−0.045,+0.028] — a null**; DFR shown unusable *within* a model |
| M4 | Minimum flip distance | [`M4_FLIP_DISTANCE_REPORT.md`](M4_FLIP_DISTANCE_REPORT.md) | done | **20.5% flip within 12 synonymous edits** vs 0.75% for random edits |
| M5 | Contrastive fine-tuning (InfoNCE + CE) | [`M5_CONTRASTIVE_REPORT.md`](M5_CONTRASTIVE_REPORT.md) | done, **retrained** | SFR 0.0758 → **0.0363**; **MFR − SFR becomes significantly positive (+0.0718 [0.0408, 0.1101])** |
| M6 | Hard-positive mining | [`M6_HARD_POSITIVES_REPORT.md`](M6_HARD_POSITIVES_REPORT.md) | done, **retrained** | **no longer separable from random positives**; costs 0.58 F1 |
| M7 | Nucleotide Transformer v2 baseline | [`M7_NT_BASELINE_REPORT.md`](M7_NT_BASELINE_REPORT.md) | done, **corrected** | SFR 0.0772 vs 0.0758 — fragility **replicates**; the null replicates too |

## Results across the three arms

Same frozen test split, same variant seeds, so arms are **paired**
(`scripts/compare_arms.py`, `results/arm_comparison_fixed.json`). Paired matters: per-arm
CIs on SFR overlap slightly and would force an "inconclusive" verdict, while the paired
interval excludes zero. Every condition changes exactly 97.51 nucleotides at p=0.3 in
every arm, verified per run.

| metric (test, p=0.3) | baseline | + contrastive | + hard positives |
|---|---|---|---|
| macro-F1 | 0.9666 | 0.9650 | 0.9592 |
| SFR (lower better) | 0.0758 | **0.0363** | 0.0435 |
| — paired Δ | — | −0.0395 [−0.0565, −0.0140] | −0.0323 [−0.0471, −0.0138] |
| SFR at p=0.05 | 0.0058 | 0.0092 (**worse**) | 0.0111 (**worse**) |
| MFR (higher better) | 0.0597 | **0.0920** (+0.0323 [0.0105, 0.0590]) | **0.1011** (+0.0414 [0.0193, 0.0691]) |
| CFR (random control) | 0.0565 | 0.0614 ns | 0.0707 ns |
| **MFR − SFR** | −0.0161 ns | **+0.0557** (Δ +0.0718 [0.0408, 0.1101]) | **+0.0576** (Δ +0.0738 [0.0420, 0.1136]) |
| SFR − CFR | +0.0193 | **−0.0251** (Δ −0.0444 [−0.0751, −0.0169]) | **−0.0273** (Δ −0.0466 [−0.0836, −0.0112]) |
| ESR missense/syn | 1.037 | **2.335** | 2.324 |
| flipped within 12 edits | 0.2050 | 0.1900 (Δ −0.0150 ns) | 0.2179 (Δ +0.0129 ns) |

Against the restated success criterion (the proposal's own version is arithmetically
unreachable — see M3): **SFR drops significantly** and **macro-F1 holds** at p=0.3;
**MFR rises significantly**, so anti-collapse is met by evidence rather than by absence
of it; **CFR does not move**, so the gain is specific to protein-preserving edits; and
**MFR − SFR becomes significantly positive from a baseline that is a genuine null** —
which was this project's intended headline and is now established.

Two honest costs. The gain is **scale-local and slightly harmful off-scale**: at p=0.05
both arms are significantly *worse* than the baseline. And **hard-positive mining is no
longer separable from random positives** on any metric, having lost the one significant
advantage (worst-case flip distance) it claimed under the contaminated control.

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

Several changed a published number; the rest changed what a number meant. All were invisible
to the code that produced them. Details in `history.md`.

1. **Dataset nondeterminism (M2.5).** `list(set(controls))` made split membership
   depend on CPython's randomised string hash. A 1.0-point difference in a published
   macro-F1 was entirely this. Fixed with `sorted()`; frozen split pinned by SHA256.
2. **Embedding pooling (during M6 prep).** `out.hidden_states[-1]` was read as "last
   layer", but DNABERT-2's custom model returns a single `(B, L, H)` tensor, so
   `[-1]` selected the last *sequence in the batch*. Pooled embeddings moved ~3.9 on
   vectors of norm ~4.4 depending on their padding partner. This invalidated M3's
   embedding-shift metric and M5's InfoNCE term; flip rates and macro-F1 were
   verified unaffected (logits agree to 1e-6, and every flip rate reproduced
   bit-for-bit after the fix). Caught only because two independent scripts computed
   the same quantity and the numbers were compared: 18x apart. It reversed one
   reported M3 finding and raised M5's success bar, which had been set at a value the
   uncorrected baseline already exceeded.
3. **`missense_recode` produced stop codons at 2.08x the edit size.** `SYNONYMS` is keyed by
   amino acid and includes `'*'`, so the "every other amino acid" pool contained all three
   stops — 3 of 60 alternatives, and at ~86 edited codons per gene, 95.1% of "missense"
   copies carried a premature stop. The MFR that four reports quoted as genetic-code
   sensitivity was mostly a nonsense signal at double the size. Full account in
   `INVALIDATION_missense_recode.md`. Inverted the baseline finding, strengthened the method,
   and destroyed the mining arm's only advantage.
4. **DNABERT-2 is a k-mer tokenizer, not per-nucleotide** — 0.2123 tokens/nt, 4096-entry
   variable-length BPE, same for base and fine-tuned. No published claim needed retracting
   (checked first); the assumption had lived only in the new, unrun `codon_position_probe.py`,
   whose alignment gate caught it. Consequence: the proposal's integrated-gradients request
   cannot answer its question, because mean token length ~4.7 nt smears codon-position
   attribution over 95.5% of nucleotides. Also pins what M2/M3 described qualitatively: 6 of
   1863 test genes exceed 512 tokens and are truncated.
   Nucleotide Transformer v2 separately turned out to be a k-mer tokenizer at 0.171 tokens/nt
   rather than per-nucleotide, so the planned `model_max_length 2048` was unnecessary
   (`results/NT_V2_TOKENIZER_FACTS.txt`, `M7_NT_BASELINE_REPORT.md`).
5. **A `weight_decay` difference between the two training scripts.**
   `ContrastiveTrainingArguments` defaults it to 0.01; `train.py` leaves it at the transformers
   default 0.0. Neither command line mentions it, so a diff of the launch scripts cannot show
   it. I checked LR, epochs, batch size, grad accumulation and warmup, found them identical,
   and wrote that no recipe confound existed. Wrong. Matched arms show the confound was real
   for the CE-only reference's absolute fragility and did **not** touch the intervention's
   effect. See `M13_HYPERPARAMETER_REPORT.md`.
6. **`is_transition` was inverted** — `(a in PURINES) != (b in PURINES)` is a transversion
   predicate. `A>G` returned `False`. Well-formed, returned a plausible boolean, fed a reported
   table, and would have reported the complement as a finding. Caught by a three-case sanity
   print in a throwaway script.
7. **`aggregate_seeds.py` silently inflated confidence intervals.** Built its row→group map
   with `enumerate(dict)`, which yields the dict's *keys*, so every row became its own cluster
   and the ARO-clustered bootstrap degraded to the row-wise one: 1863 clusters instead of 925,
   CI [+0.061, +0.083] instead of the published [+0.041, +0.110]. **The point estimate was
   identical**, so the usual defence — does it reproduce the number you trust — passed while
   the interval, which is the entire content of the claim, was 2.8x too narrow. I made the same
   `enumerate` mistake a second time in a throwaway analysis script the same day, which is the
   argument for pinning it in the test suite rather than in attention.

The recurring shape, across all seven: a test or a check that confirms the **label** on a
quantity rather than the **claim** about it. "The control is size-matched" checked a name
instead of a nucleotide count; "last layer" checked a phrase instead of a return type;
"missense control" checked a function name instead of a stop-codon count; the aggregator
reproduced a known point estimate while its interval was wrong by 2.8x.

## Extensions beyond M7 (M8-M13)

M1-M7 cover the proposal's numbered milestones. These six cover the analyses the proposal's
*Expected results / Ablations* paragraphs ask for and that M1-M7 left undone.

| ID | Question | Answer | Report |
|----|----------|--------|--------|
| M8 | Do the headline claims survive three training seeds? | **Yes for SFR and MFR−SFR (3/3, each with CI excluding zero). No for flip-within-budget (0/3, signs disagree).** Baseline SFR ranges 0.0758-0.1251 across seeds; the published 0.0758 was the least fragile. | `M8_SEED_REPLICATES_REPORT.md` |
| M9 | Does the destructive (missense) negative do the work, or would any contrastive negative serve? | **The missense negative specifically.** Without it, SFR and accuracy are the best in the project but MFR−SFR is +0.0115 [−0.0044, +0.0534]; paired against the published arm it loses 0.0442 [−0.0638, −0.0292] of discrimination. | `M9_ABLATION_REPORT.md` |
| M10 | Does the model weight codon positions 1-2 more than position 3? | **Not measurable as posed.** Single-nucleotide edits flip 0.05-0.3% of the time in every cell — below the sensitivity threshold, not a null about position. Integrated gradients are flat but 95.5% of attributed nucleotides sit in a token crossing a codon boundary, so the flatness is nearly uninformative. | `M10_CODON_POSITION_REPORT.md` |
| M11 | UMAP before/after — is the embedding doing what we intended? | **The baseline has no syn/missense geometry**: ratio 0.953, and for **58.7% of genes** the missense copy is *nearer* the anchor. Contrastive: ratio 2.343, wrong-order fraction 0.040. The distinction is induced, not sharpened. | `M11_EMBEDDING_MAPS_REPORT.md` |
| M12 | Which codon is behind a single-edit flip, and does the intervention rescue those genes? | **The fragile genes are broadly porous, not delicately balanced** — ~109 flipping single edits each, 17.2% of all eligible edits — and **nothing distinguishes flipping edits from any other synonymous edit** (enrichment ×1.00 position, ×0.98 transition, ×1.00 5′, +0.002 GC). The intervention moves them rightward (20/20 at d=1 → 1/20) but only 4/20 past the budget. | `M12_CASE_STUDY_REPORT.md` |
| M13 | Dose-response in λ and in training-time p, on test rather than dev. | **λ ladder confirms the objective.** **p=0.2 significantly beats the published p=0.5** (+0.0557 [+0.0367, +0.0900]) — a selection failure, since dev loss is blind to MFR−SFR. A `weight_decay` confound was found, bounded, and shown not to affect the headline. | `M13_HYPERPARAMETER_REPORT.md` |

## Two structural facts that constrain what the proposal's own framing can support

Established from enumeration and measurement, before any model comparison:

- **`pos2_syn` does not exist.** No amino acid has two codons differing only at position 2, so
  "sensitivity to a harmless edit at codon position 2" is not a measurable quantity. The
  proposal's "first two positions versus the third" test is only partly well-posed: the fully
  specified comparison is missense across all three positions; synonymous can be compared only
  between positions 1 and 3.
- **Synonymous single-nucleotide options are 95.7% position 3** (4.3% position 1, 0% position 2,
  over 50 frozen-test genes). Any "flipping edits sit at position 3" claim is therefore a null
  unless expressed as an enrichment against that background, which is why M10 and M12 emit
  enrichment ratios rather than raw fractions.
- **DNABERT-2 is a k-mer tokenizer, not per-nucleotide** — 0.2123 tokens/nt, 4096-entry
  variable-length BPE, identical for base and fine-tuned models. This is what makes the
  proposal's integrated-gradients request unable to answer its question: mean token length ~4.7
  nt means codon-position attribution is smeared, measured at 95.5% of nucleotides. No
  published claim needed retracting; the assumption had lived only in the new, unrun probe,
  whose alignment gate caught it.

## Environment

Rebuild from a bare clone: see `REPRODUCE.md`. Load-bearing pins in
`requirements.txt` (`setuptools<81`, `pyarrow==14.0.2`, `numpy==1.24.4`,
`transformers==4.29.2`); DNABERT_2 cloned from `MAGICS-LAB/DNABERT_2` at `f25bed9`
and patched by `scripts/patch_dnabert2_attention.sh`.
