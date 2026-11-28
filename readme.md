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

Milestones M1–M7 (the proposal's numbered milestones) and M8–M13 (its expected-results and
ablation analyses) are complete. **[milestones.md](milestones.md)** states the question each
milestone asked and the answer it got, with every number re-extracted from the result JSONs. Each
milestone also has a full report — method, findings, deviations from the proposal, and whether the
expected result appeared — in [`milestone reports/`](milestone%20reports/). Commands, timings and
the load-bearing environment pins are in [REPRODUCE.md](REPRODUCE.md).

| Milestone | What | Report |
| --- | --- | --- |
| M1 | CARD data pipeline + codon variant generators | `milestone reports/M1_DATA_PIPELINE_REPORT.md` |
| M2 | DNABERT-2 baseline, macro-F1 0.9666 | `milestone reports/M2_DNABERT2_BASELINE_REPORT.md` |
| M2.5 | Determinism fix + frozen canonical split (SHA256) | `milestone reports/M2_5_FROZEN_DATASET_REPORT.md` |
| M3 | Robustness harness; baseline fragility | `milestone reports/M3_ROBUSTNESS_REPORT.md` |
| M4 | Minimum flip distance under synonymous edits | `milestone reports/M4_FLIP_DISTANCE_REPORT.md` |
| M5 | Contrastive fine-tuning (InfoNCE + CE) | `milestone reports/M5_CONTRASTIVE_REPORT.md` |
| M6 | Hard-positive mining | `milestone reports/M6_HARD_POSITIVES_REPORT.md` |
| M7 | Nucleotide Transformer v2 second backbone | `milestone reports/M7_NT_BASELINE_REPORT.md` |
| M8 | Three-seed replicates of every headline | `milestone reports/M8_SEED_REPLICATES_REPORT.md` |
| M9 | Destructive-negative ablation | `milestone reports/M9_ABLATION_REPORT.md` |
| M10 | Codon-position sensitivity + integrated gradients | `milestone reports/M10_CODON_POSITION_REPORT.md` |
| M11 | UMAP of genes with their variants, before/after | `milestone reports/M11_EMBEDDING_MAPS_REPORT.md` |
| M12 | Case study: the codon behind a single-edit flip | `milestone reports/M12_CASE_STUDY_REPORT.md` |
| M13 | λ and edit-rate dose-response on test metrics | `milestone reports/M13_HYPERPARAMETER_REPORT.md` |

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

## What the extensions added (M8–M13)

**The two headline claims replicate across three seeds; the worst-case one does not.**
`MFR − SFR` moves positively in 3/3 seeds with each interval excluding zero (+0.0718,
+0.0897, +0.1276), and the SFR reduction likewise 3/3. **Flip-within-budget replicates in 0/3
and the signs disagree**: contrastive training makes random silent mutations unlikely to change
the answer and leaves targeted adversarial search exactly as effective. Also, the baseline's
own SFR is 0.0758 / 0.1135 / 0.1251 across seeds — **the 0.0758 quoted throughout this readme is
the least fragile of three**, and the qualitative claim is if anything understated.

**The discrimination comes specifically from protein-changing negatives.** Remove them and SFR
(0.0304) and macro-F1 (0.9699) become the best in the project — and `MFR − SFR` is +0.0115
[−0.0044, +0.0534], paired against the published arm −0.0442 [−0.0638, −0.0292]. Without those
negatives the model just stops flipping: SFR, CFR *and* MFR all fall. Had the project reported
the metric the proposal named, it would have crowned the ablated arm.

**The baseline embedding has no synonymous/missense geometry at all.** Anchor→synonymous 2.134
vs anchor→missense 2.034, ratio 0.953, and for **58.7% of genes the protein-changing copy is the
nearer one**. Contrastive training takes the ratio to 2.343 and the wrong-order fraction to
0.040. There was nothing to sharpen; the distinction is induced.

**The fragile genes are porous, not balanced, and nothing about their flipping edits is
special.** The 20 genes that flip on one synonymous edit average ~109 flipping single edits
each — 17.2% of every synonymous single-nucleotide change available to them — and against the
background of all eligible edits the enrichment is ×1.00 on codon position, ×0.98 on
transitions, ×1.00 on gene position, +0.002 on local GC. There is no codon-level mechanism to
find. The intervention moves these genes rightward (20/20 at one edit → 1/20) but only 4/20
past the search budget.

**There is a codon-position effect and it is not the predicted one.** Among protein-changing
edits, position makes no difference (all pairwise comparisons null in all four runs). The only
positional effect is within synonymous edits, where position 1 flips ~3× more than position 3 —
and at position 1 a *protein-identical* edit is more disruptive than a *protein-changing* one,
the reverse of what understanding the genetic code would produce. Contrastive training changes
positional sensitivity not at all. The integrated-gradients analysis the proposal requested
cannot address this: DNABERT-2 is a k-mer tokenizer and 95.5% of attributed nucleotides sit in a
token crossing a codon boundary.

**The published hyperparameters are not optimal.** Training-time p=0.2 beats the published
p=0.5 on the primary metric by +0.0557 [+0.0367, +0.0900] paired. Selection used dev loss,
which is nearly blind to `MFR − SFR` — the sweep never measured the thing the method exists to
improve. Reported as a selection failure rather than quietly re-selected post hoc.

## Corrections that changed published numbers

Seven, all invisible to the code that produced them, all in `history.md` and
described with their recurring shape in `milestones.md`:

1. `list(set(controls))` made dataset membership depend on CPython's randomised string
   hash. A 1.0-point difference in a published macro-F1 was entirely this.
2. `out.hidden_states[-1]` reads as "last layer" but DNABERT-2 returns a single
   `(B, L, H)` tensor, so it selected the last *sequence in the batch*. Embeddings
   moved ~3.9 on vectors of norm ~4.4 depending on their padding partner. This
   reversed a reported M3 finding (the ratio was 1.34, not 0.979) and set back M5's
   success bar, which had been placed at a value the uncorrected baseline already
   exceeded.
3. `missense_recode` put a premature stop into 95.1% of its copies at 2.08x the edit size,
   because `SYNONYMS` includes the `'*'` key. The MFR four reports quoted as genetic-code
   sensitivity was mostly stop codons and edit size. Full account:
   [`INVALIDATION_missense_recode.md`](INVALIDATION_missense_recode.md).
4. **DNABERT-2 is a k-mer tokenizer**, 0.2123 tokens/nt, not per-nucleotide. No published claim
   needed retracting — checked first — but it makes the proposal's IG request unable to answer
   its question, and it pins what M2/M3 described qualitatively: 6 of 1863 test genes exceed
   512 tokens and are truncated. Nucleotide Transformer v2 separately turned out to be k-mer at
   0.171 tokens/nt, so the planned `model_max_length 2048` was unnecessary.
5. A **`weight_decay` difference between the two training scripts** — 0.01 from a dataclass
   default in one, 0.0 from the transformers default in the other, mentioned on neither command
   line, so a diff of the launch scripts cannot show it. Real for the CE-only reference's
   absolute fragility; it does not touch the intervention's effect.
6. **`is_transition` was inverted** — it computed transversions. Well-formed, returned a
   plausible boolean, fed a reported table, and would have reported the complement as a finding.
7. **`aggregate_seeds.py` silently inflated confidence intervals** by building its row→group map
   with `enumerate(dict)`, which yields keys: 1863 clusters instead of 925, CI 2.8x too narrow,
   and an **identical point estimate**, so the usual "does it reproduce the known number"
   defence passed while the interval — the entire content of the claim — was wrong.

An earlier version of this readme stated the buggy 0.979 ratio as the M3 headline.

## Out of scope for now

MEGARes multi-class, and the proposal's four-model × two-dataset grid. The codon-bias probe —
checking that contrastive training does not destroy codon-usage signal — was not built, and
M10 now gives it a reason to matter: the one positional effect found is most plausibly
distributional, which is a claim about codon usage that was not tested.

Among the proposal's own asks, the remaining gaps are: replicating M9 and M13 across seeds (both
single-seed, and M13's p=0.2 result is the one that would change what someone should run);
temperature, fixed at τ=0.1 everywhere and never varied on test; selecting on dev `MFR − SFR`
rather than dev loss; and a grouped split by ARO family, since the current split lets
near-identical alleles straddle train and test.
