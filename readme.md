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

**There is no detectable genetic-code structure at matched edit size.** This was the
project's most-cited finding and it is retracted. `missense_recode` — the control meant
to isolate "did the amino acid change?" — was putting a premature stop codon into 95.1%
of its copies and changing 2.08x as many nucleotides as the synonymous positive, so the
reported MFR − SFR of +0.049 was measuring edit size and stop codons, not protein
consequence. Corrected, MFR − SFR is −0.0161 [−0.0454, +0.0276] for DNABERT-2 and
+0.0060 [−0.0113, +0.0356] for NT v2: both span zero, and the two models disagree in
sign. The decisive check needed no retraining — purely *silent* recodings reach SFR
0.2907 at 195 nt, more than double the 0.1247 MFR that was being credited to
protein-awareness. Full account in `INVALIDATION_missense_recode.md`.

**Worst case is far closer than typical case.** 20.5% of test genes flip within 12
synonymous edits under greedy search, versus 0.75% for 12 random synonymous edits — a
27x gap. Random recodings, which is what SFR samples, badly understate closeness to
the boundary. This result is untouched by the correction: the flip search explores
synonymous edits only.

**Contrastive training creates the discrimination the baseline lacks.** SFR 0.0758 →
0.0363 (paired Δ −0.0395 [−0.0565, −0.0140]) at no cost to capability (macro-F1 0.9666 →
0.9650). The headline is the derived quantity: MFR − SFR moves from a genuine null
(−0.0161 [−0.0454, +0.0276]) to **+0.0557, paired Δ +0.0718 [+0.0408, +0.1101]**, and CFR
stays put while SFR falls, so the model ends up significantly more robust to a synonymous
recoding than to a random substitution of identical size. Note the direction of the
history here: the contaminated control made the baseline look like it already had this
property, so the method could only appear to nudge it. Correcting the control did not
shrink the finding — it created it. Two costs, both real: the gain is **scale-local and
slightly harmful off-scale**, with both trained arms significantly *worse* than the
baseline at p=0.05, and macro-F1 falls rather than rises as it had appeared to.

**Hard-positive mining does not separate from random positives.** Under the contaminated
control it was the one arm with a significant worst-case flip-distance improvement
(−0.032 [−0.087, −0.003]). With clean negatives neither arm's flip-distance change clears
zero and the point estimates swap order — random 0.1900 (Δ −0.0150), hard 0.2179
(Δ +0.0129) — while mining costs a further 0.58 macro-F1 points. The proposal's
prediction about mining is not supported, and neither is this milestone's earlier
conclusion that mining was worth it for worst-case robustness specifically.

**Fragility replicates on a second backbone; the null does too.** NT v2 gives SFR
0.0772 vs 0.0758 — agreement to 0.14 points on the metric that never depended on the
broken control. Corrected MFR is 0.0832 vs 0.0597, so the models agree closely on
synonymous sensitivity and differ on response to edit magnitude. Both agree that
neither distinguishes protein-changing from protein-preserving edits at matched size.

## Corrections that changed published numbers

Four, all invisible to the code that produced them, all in `history.md`:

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
