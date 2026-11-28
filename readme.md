# Contrastive Robustness for Genome Language Models

DNA is a string of nucleotides A, C, T and G. Nucleotide triplets are called codons,
most of which correspond to an amino acid, the fundamental element of proteins. There
are 64 different codons; however, they only make 20 distinct types of amino acids.
Because some codons make the same amino acid, it may be harmless to modify a nucleotide
in a DNA sequence if the final protein turns out to be identical.

Genome Language Models (gLMs) such as DNABERT-2 are transformers pretrained on DNA
sequences. They can be fine-tuned for downstream tasks, such as classifying what DNA
sequences lead to antibiotic-resistant proteins, and which do not.

Our goal for this project is to identify whether existing gLMs are robust to input
nucleotide modifications in the task of classifying for antibacterial resistance.
DNABERT-2 and the Nucleotide Transformer will be our baselines. Because we know which
codons have synonyms and which do not, we could cheaply create a variety of input
sequences.

## Status

Milestones M1–M7 are complete. Each has its own report at the repository root with
method, findings, deviations from the proposal, and whether the expected result
appeared — start at [MILESTONES.md](MILESTONES.md). Commands, timings and the
load-bearing environment pins are in [REPRODUCE.md](REPRODUCE.md).

| Milestone | What | Report |
| --- | --- | --- |
| M1 | CARD data pipeline + codon variant generators | `M1_DATA_PIPELINE_REPORT.md` |
| M2 | DNABERT-2 baseline, macro-F1 0.9666 | `M2_DNABERT2_BASELINE_REPORT.md` |
| M2.5 | Determinism fix + frozen canonical split (SHA256) | `M2_5_FROZEN_DATASET_REPORT.md` |
| M3 | Robustness harness; baseline fragility | `M3_ROBUSTNESS_REPORT.md` |
| M4 | Minimum flip distance under synonymous edits | `M4_FLIP_DISTANCE_REPORT.md` |
| M5 | Contrastive fine-tuning (InfoNCE + CE) | `M5_CONTRASTIVE_REPORT.md` |
| M6 | Hard-positive mining | `M6_HARD_POSITIVES_REPORT.md` |
| M7 | Nucleotide Transformer v2 second backbone | `M7_NT_BASELINE_REPORT.md` |

## What was found

**The baseline is fragile to harmless edits, but much of it is generic edit
sensitivity.** SFR (synonymous flip rate) is 0.0758 at p=0.3 — but an unconstrained
random-substitution control, with no protein guarantee at all, flips 0.0565, and for
Nucleotide Transformer the control flips *more* than the synonymous set. Fragility to
synonymy is real but partly indistinguishable from fragility to edits.

**There is weak genetic-code structure, and it is measurable once the comparison is
size-matched.** `missense_recode` edits the same codon positions under the same seed,
so MFR − SFR (+0.049) and the missense/synonymous embedding shift ratio (1.34) are
interpretable in a way the proposal's DFR and destructive/synonymous ESR are not.

**Worst case is far closer than typical case.** 20.5% of test genes flip within 12
synonymous edits under greedy search, versus 0.75% for 12 random synonymous edits — a
27x gap. Random recodings, which is what SFR samples, badly understate closeness to
the boundary.

**Contrastive training works, within limits.** SFR 0.0758 → 0.0383 (paired CI excludes
zero), macro-F1 0.9666 → 0.9698, and the missense/synonymous embedding shift ratio
doubles to 2.68. But the gain is *scale-local*: at p=0.05 and p=0.1 there is no
benefit at all. And the intended headline — that MFR − SFR widens — is **not
statistically established**; its paired CI includes zero.

**Hard-positive mining helps the worst-case metric and nothing else clearly.** It is
the only arm that significantly reduces the fraction of genes flippable within 12
edits (−3.2 points), which is what the proposal predicted mining would improve. It
costs 0.95 macro-F1 points, and it makes small-edit robustness significantly *worse*.
Its advantage over random positives is inside the noise.

**The findings replicate on a second backbone.** NT v2 gives SFR 0.0772 vs 0.0758 and
MFR 0.1200 vs 0.1247 — so this is about the task and this model family, not about
DNABERT-2.

## Corrections that changed published numbers

Three, all invisible to the code that produced them, all in `history.md`:

1. `list(set(controls))` made dataset membership depend on CPython's randomised string
   hash. A 1.0-point difference in a published macro-F1 was entirely this.
2. `out.hidden_states[-1]` reads as "last layer" but DNABERT-2 returns a single
   `(B, L, H)` tensor, so it selected the last *sequence in the batch*. Embeddings
   moved ~3.9 on vectors of norm ~4.4 depending on their padding partner. This
   reversed a reported M3 finding (the ratio was 1.34, not 0.979) and set back M5's
   success bar, which had been placed at a value the uncorrected baseline already
   exceeded.
3. Nucleotide Transformer v2 was assumed to tokenise one token per nucleotide and need
   `model_max_length 2048`. Measured, it is a k-mer tokenizer at 0.171 tokens/nt and
   512 truncates nothing.

An earlier version of this readme stated the buggy 0.979 ratio as the M3 headline.

## Out of scope for now

MEGARes multi-class, the proposal's four-model × two-dataset × three-seed grid, seed
replicates, the UMAP / integrated-gradients analyses, and the codon-bias probe. Seed
replicates are the most consequential omission: several results here rest on single
runs whose confidence intervals are wide enough that the honest verdict is "not
detected" rather than "no effect".
