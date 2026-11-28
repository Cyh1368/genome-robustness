# Milestones — what each one asked, and what it found

Project root index for [Contrastive Robustness for Genome Language Models](readme.md).
Each milestone has a full report in [`milestone reports/`](milestone%20reports/); this file
states the question and the answer.

**Every number below was re-extracted from the result JSONs in `results/` for this document**,
not copied from the milestone reports. Where a report and the JSONs disagreed, the JSONs won and
the report was corrected. Notes on number provenance are at the bottom.

---

## The task, in one paragraph

Fine-tune a genome language model to say *yes/no: is this gene an antibiotic-resistance gene?*
from its nucleotide sequence, then ask whether the model is **robust to changes that do not alter
the protein** (synonymous recoding) while **staying sensitive to changes that do** (missense
recoding). A model that has learned anything about the genetic code should distinguish them.
Robustness is measured as flip rate under recodings at matched edit size; the intervention is
contrastive (InfoNCE) fine-tuning that pulls synonymous copies toward the anchor and pushes
protein-changing copies away.

## The dataset, so the denominators below mean something

Frozen split `card_amr_binary_v1`, pinned by SHA256 in `results/dataset_manifest_card_amr_binary_v1.json`.

| split | rows | positives | controls | median length | SHA256 |
|---|---|---|---|---|---|
| train | 8,802 | 4,401 | 4,401 | 861 nt | `0469b59f…` |
| dev | 1,886 | 943 | 943 | 864 nt | `06b7d1f9…` |
| test | 1,888 | 944 | 944 | 861 nt | `818c3103…` |

Test set: **1,863 of 1,888 rows (98.7%) are valid CDS** and enter the robustness metrics; the
other 25 are non-CDS controls. 944 test rows carry an ARO term (941 distinct); the rest fall back
to a genome label (4 distinct). Confidence intervals cluster on **925 groups** over the 1,863
valid rows, so correlated alleles of the same resistance gene do not count as independent
observations.

## The metrics, because most disputes in this project were about these

- **SFR** — synonymous flip rate. Protein-identical recoding; fraction of variants that change the
  prediction. Lower is more robust.
- **CFR** — control flip rate. Random substitutions with no protein guarantee, same edit size.
- **MFR** — missense flip rate. Protein-changing recoding, **exactly** the same codon positions and
  nucleotide count as the synonymous variant, no stop codons.
- **DFR** — destructive flip rate (frameshift / nonsense). Tiny edit size, catastrophic effect.
- **MFR − SFR** — the project's primary quantity. Both conditions change the same number of
  nucleotides, so a positive value means the model distinguishes protein consequence, not edit
  size.
- **ESR** — embedding shift ratio, missense over synonymous.
- **Flip-within-budget** — whether a *targeted greedy search* finds ≤12 single-nucleotide
  synonymous edits that flip the prediction. Adversarial, unlike SFR.

At p=0.3 all three of SFR / MFR / CFR change **97.51 nucleotides** on average. That equality is
the whole point and it is the thing that broke once (see Corrections).

---

# M1 — Data pipeline and variant generators

**Question.** Can we build a reproducible CARD-derived binary classification dataset and a set of
codon-level variant generators whose protein-level guarantees are actually true?

**Answer: yes, after two fixes.** 1,863 of 1,888 test rows are valid CDS; all generator invariants
hold on the frozen split. The generators are `synonymous_recode`, `missense_recode`, `frameshift`,
`nonsense`, `random_substitute`.

Two defects were found and fixed here, one at M2.5 and one much later:
`list(set(controls))` made split membership depend on CPython's randomised string hash, and
`missense_recode` was generating stop codons at twice the intended edit size. The second one
invalidated four reports; see [Corrections](#corrections-that-changed-what-published-numbers-mean).

→ [`milestone reports/M1_DATA_PIPELINE_REPORT.md`](milestone%20reports/M1_DATA_PIPELINE_REPORT.md)

# M2 — DNABERT-2 baseline

**Question.** Can DNABERT-2 be fine-tuned on this task well enough that robustness results mean
something?

**Answer: yes.** On the frozen test split:

| metric | value |
|---|---|
| accuracy | 0.9666 |
| macro-F1 | 0.9666 |
| Matthews correlation | 0.9336 |
| precision / recall | 0.9670 / 0.9666 |
| eval loss | 0.1351 |

Capability is not the bottleneck, so any robustness finding is about the decision geometry rather
than a model that cannot do the task.

→ [`milestone reports/M2_DNABERT2_BASELINE_REPORT.md`](milestone%20reports/M2_DNABERT2_BASELINE_REPORT.md)

# M2.5 — Freeze the dataset

**Question.** Are the numbers reproducible, or does the split move under us?

**Answer: it moved.** `list(set(controls))` ordered the control rows by CPython's per-process
string hash, so split membership changed between runs. A **1.0-point difference in a published
macro-F1 was entirely this.** Fixed with `sorted()`; the split is now frozen with a SHA256
manifest and every downstream job verifies checksums before touching a GPU.

→ [`milestone reports/M2_5_FROZEN_DATASET_REPORT.md`](milestone%20reports/M2_5_FROZEN_DATASET_REPORT.md)

# M3 — Robustness harness and baseline fragility

**Question.** How fragile is the baseline to harmless edits, and does it already distinguish
protein-changing from protein-preserving edits at matched edit size?

**Answer: substantially fragile, and no — it does not distinguish them.** Seed 42, p=0.3, 1,863
valid CDS, 925 clusters:

| metric | value | 95% CI |
|---|---|---|
| SFR | 0.0758 | [0.0489, 0.0994] |
| CFR | 0.0565 | [0.0470, 0.0731] |
| MFR | 0.0597 | [0.0489, 0.0809] |
| **MFR − SFR** | **−0.0161** | **[−0.0454, +0.0276]** |
| DFR frameshift / nonsense / combined | 0.0020 / 0.0026 / 0.0023 | — |
| ESR missense / synonymous | 1.0371 | — |
| ESR destructive / synonymous | 0.0832 | — |
| macro-F1 (valid CDS rows) | 0.9667 | — |

Three things follow. Fragility to synonymy is largely **generic edit sensitivity**: an
unconstrained random substitution with no protein guarantee at all flips 0.0565 against SFR's
0.0758. `MFR − SFR` **spans zero** — there is no detectable genetic-code structure at matched
edit size. And the destructive conditions flip at ~0.002, roughly **30× below** SFR, which is why
DFR was abandoned as the destructive control: comparing it to SFR compares 1 nucleotide to 98.

**The decisive control needed no retraining.** Purely *synonymous* recodings pushed to larger edit
counts reach SFR **0.2301 / 0.2907 / 0.3340 at 162.5 / 195.1 / 227.5 nucleotides**. At 195 nt —
the size the contaminated missense control was actually using — silent edits flip 29.1%, more than
double the 12.5% that had been credited to protein-awareness. That single eval job settled the
invalidation.

→ [`milestone reports/M3_ROBUSTNESS_REPORT.md`](milestone%20reports/M3_ROBUSTNESS_REPORT.md)

# M4 — Minimum flip distance

**Question.** How close is the nearest *harmless* sequence that changes the prediction?

**Answer: much closer than the typical case suggests.** Greedy DeepFool-style search over
single-nucleotide synonymous edits, budget 12, 16 candidates per step, 355,770 GPU queries:

- **20.50% of test genes flip within 12 synonymous edits** [0.1908, 0.2243].
- 12 *random* synonymous edits flip **0.75%** — a **27× gap** between chosen and random edits at
  the same edit count.
- Distance histogram rises monotonically: 20 genes flip at d=1, 45 at d=12. Median distance among
  flipped genes 8.0, mean 7.72.
- **79.50% of genes (1,481) never flip inside the budget** — the budget right-censors most of the
  data, which limits what the distance comparison can say.
- Each step tried 16 of ~290 recodable positions (5.5% coverage), so the search is a lower bound
  on flip rate and an upper bound on distance.

Random recodings, which is what SFR samples, badly understate closeness to the boundary. This
result is untouched by the missense correction: the search explores synonymous edits only.

→ [`milestone reports/M4_FLIP_DISTANCE_REPORT.md`](milestone%20reports/M4_FLIP_DISTANCE_REPORT.md)

# M5 — Contrastive fine-tuning

**Question.** Does InfoNCE training with a synonymous positive and a missense negative reduce
fragility without costing capability, and does it create the syn/missense discrimination the
baseline lacks?

**Answer: yes to all three, and the discrimination is created rather than sharpened.** λ=1.0,
p=0.5, τ=0.1, seed 42. Paired ARO-clustered bootstrap against the same-seed baseline:

| metric | baseline | contrastive | paired difference |
|---|---|---|---|
| SFR p=0.3 | 0.0758 | **0.0363** | **−0.0395 [−0.0565, −0.0140]** |
| MFR p=0.3 | 0.0597 | **0.0920** | **+0.0323 [+0.0105, +0.0590]** |
| **MFR − SFR** | −0.0161 | **+0.0557** | **+0.0718 [+0.0408, +0.1101]** |
| CFR p=0.3 | 0.0565 | 0.0614 | +0.0049 [−0.0117, +0.0238] — no change |
| DFR combined | 0.0023 | 0.0027 | +0.0004 [−0.0015, +0.0023] — no change |
| ESR missense/synonymous | 1.0371 | **2.3353** | — |
| macro-F1 | 0.9667 | 0.9651 | −0.16 points |

The headline is the third row: a genuine null becomes a **significant positive**. CFR stays put
while SFR falls, so the gain is specific to synonymous edits rather than general rigidity.

Three honest costs. macro-F1 **falls** rather than rising. The gain is **scale-local** — at p=0.05
this arm is significantly *worse* than the baseline (+0.0034 [+0.0004, +0.0074]). And
**flip-within-budget does not improve**: 0.1900 against the baseline's 0.2050, Δ −0.0150
[−0.0495, +0.0105]. M8 later showed that non-improvement is the stable story, not noise.

→ [`milestone reports/M5_CONTRASTIVE_REPORT.md`](milestone%20reports/M5_CONTRASTIVE_REPORT.md)

# M6 — Hard-positive mining

**Question.** Does replacing random synonymous positives with the *most displaced* of K=32 mined
candidates beat random positives?

**Answer: no. The proposal's prediction is unsupported, and so was this project's earlier
contrary conclusion.** With contaminated negatives the hard arm had looked like the one arm with a
significant worst-case flip-distance improvement; with clean negatives neither arm clears zero and
the point estimates **swap order**:

| arm | flip-within-budget | Δ vs baseline 0.2050 |
|---|---|---|
| random positives (M5) | 0.1900 | −0.0150 [−0.0495, +0.0105] |
| mined hard positives | 0.2179 | **+0.0129 [−0.0453, +0.0467]** |

On the primary metric the hard arm is indistinguishable from the random arm
(MFR − SFR +0.0576, paired Δ +0.0738 [+0.0420, +0.1136] — versus the random arm's +0.0718
[+0.0408, +0.1101]) while costing capability: macro-F1 **0.9608** against 0.9651 for random
positives and 0.9667 for the baseline, so **−0.43 points versus the arm it was supposed to beat**
and −0.59 versus the baseline. ESR 2.3236, essentially the same as random's 2.3353.

Two methodological traps recorded here: the proposal says "hard *negative* mining" but the method
mines hard *positives*; and `frac_hard_beats_random` with K=32 has a null expectation of
31/32 = 0.969, so it is self-fulfilling.

→ [`milestone reports/M6_HARD_POSITIVES_REPORT.md`](milestone%20reports/M6_HARD_POSITIVES_REPORT.md)

# M7 — Second backbone

**Question.** Does the fragility replicate on a different model family, and does the null?

**Answer: both replicate.** Nucleotide Transformer v2-100m, fine-tuned identically:

| metric | DNABERT-2 | NT v2 |
|---|---|---|
| SFR p=0.3 | 0.0758 [0.0489, 0.0994] | **0.0772** [0.0382, 0.1191] |
| CFR p=0.3 | 0.0565 | 0.0793 [0.0484, 0.1150] |
| MFR p=0.3 | 0.0597 | 0.0832 [0.0580, 0.1119] |
| **MFR − SFR** | −0.0161 [−0.0454, +0.0276] | **+0.0060** [−0.0115, +0.0352] |
| DFR combined | 0.0023 | **0.0375** |
| ESR missense/synonymous | 1.0371 | 0.9342 |
| macro-F1 | 0.9667 | 0.9506 |

Synonymous fragility agrees to **0.14 points** on the one metric that never depended on the broken
control. Both models' `MFR − SFR` intervals span zero, and they **disagree in sign** — which is
itself the point: two models that cannot agree on the direction are two models with no such
distinction to find. NT's CFR exceeds its SFR, and its DFR is **16× DNABERT-2's**, so NT is far
more sensitive to frame destruction and far less to synonymy.

→ [`milestone reports/M7_NT_BASELINE_REPORT.md`](milestone%20reports/M7_NT_BASELINE_REPORT.md)

---

# M8 — Three-seed replicates

**Question.** Do the headline claims survive three training seeds, or did seed 42 flatter us?

**Answer: the two headline claims replicate 3/3; the worst-case claim replicates 0/3.**
Variant seed held at 0 across replicates so every comparison stays paired on identical recodings.

| arm | seed | ΔSFR | ΔMFR | **Δ(MFR − SFR)** | macro-F1 arm / base |
|---|---|---|---|---|---|
| contrastive | 7 | −0.0730 [−0.1064, −0.0152] | +0.0167 [−0.0140, +0.0558] | **+0.0897 [+0.0349, +0.1558]** | 0.9646 / 0.9624 |
| contrastive | 13 | −0.0916 [−0.1553, −0.0106] | +0.0361 [+0.0103, +0.0738] | **+0.1276 [+0.0703, +0.2013]** | 0.9613 / 0.9683 |
| contrastive | 42 | −0.0395 [−0.0565, −0.0140] | +0.0323 [+0.0105, +0.0590] | **+0.0718 [+0.0408, +0.1101]** | 0.9651 / 0.9667 |
| hard | 7 | −0.0805 [−0.1252, −0.0104] | +0.0394 [+0.0096, +0.0802] | +0.1199 [+0.0700, +0.1846] | 0.9613 / 0.9624 |
| hard | 13 | −0.0944 [−0.1613, −0.0091] | +0.0421 [+0.0171, +0.0842] | +0.1364 [+0.0842, +0.2028] | 0.9586 / 0.9683 |
| hard | 42 | −0.0323 [−0.0471, −0.0138] | +0.0414 [+0.0193, +0.0691] | +0.0738 [+0.0420, +0.1136] | 0.9608 / 0.9667 |

- **SFR reduction: 3/3 seeds, every interval excluding zero, signs agree.**
- **MFR − SFR positive: 3/3 seeds, every interval excluding zero, signs agree.**
- **Flip-within-budget: 0/3, and the signs disagree** (−0.0011, +0.0075, −0.0150).

**What does not replicate is the most interesting negative result of the extension work.**
Contrastive training halves the flip rate of *random* silent variants and leaves a *targeted*
adversarial search exactly as effective. M5 could not see this because it had one seed.

**The baseline's own seed spread changes how M3 should be read:**

| seed | SFR | MFR | MFR − SFR | macro-F1 |
|---|---|---|---|---|
| 42 | 0.0758 | 0.0597 | −0.0161 | 0.9667 |
| 7 | 0.1135 | 0.0673 | −0.0462 | 0.9624 |
| 13 | 0.1251 | 0.0611 | −0.0640 | 0.9683 |

The 0.0758 quoted throughout this project is **the least fragile of three models**. M3's null
verdict survives — `MFR − SFR` is negative in 3/3 seeds but its interval excludes zero in **0/3** —
but with a sharper statement: a consistent hint of *inversion*, not established.

**A ceiling worth stating:** with three seeds, no sign-consistency argument can reach p < 0.05
(1/8 = 0.125 is the floor). "Replicated 3/3" is not a p-value. What carries the result is that each
seed independently has an interval excluding zero.

→ [`milestone reports/M8_SEED_REPLICATES_REPORT.md`](milestone%20reports/M8_SEED_REPLICATES_REPORT.md)

# M9 — Destructive-negative ablation

**Question.** Does the missense negative do the work, or would any contrastive negative serve?

**Answer: the missense negative specifically — and this ablation is the project's cleanest
mechanistic result.**

| metric | baseline | **no destructive negatives** | contrastive (published) |
|---|---|---|---|
| SFR p=0.3 | 0.0758 | **0.0304** | 0.0363 |
| CFR p=0.3 | 0.0565 | 0.0353 | 0.0614 |
| MFR p=0.3 | 0.0597 | 0.0419 | 0.0920 |
| **MFR − SFR** | −0.0161 | **+0.0115** | **+0.0557** |
| ESR missense/synonymous | 1.0371 | 1.3208 | 2.3353 |
| DFR combined | 0.0023 | 0.0016 | 0.0027 |
| macro-F1 | 0.9667 | **0.9699** | 0.9651 |

Paired against the published arm — the apt comparison for an ablation:

| metric | contrastive | no destructive neg | paired difference |
|---|---|---|---|
| **MFR − SFR** | 0.0557 | 0.0115 | **−0.0442 [−0.0638, −0.0292]** |
| MFR | 0.0920 | 0.0419 | −0.0501 [−0.0727, −0.0329] |
| CFR | 0.0614 | 0.0353 | −0.0261 [−0.0388, −0.0166] |
| SFR | 0.0363 | 0.0304 | −0.0059 [−0.0111, −0.0007] |

Removing protein-changing negatives costs **0.044 of the 0.072 discrimination gained — a 61% loss,
interval excluding zero**. Against the baseline alone the ablated arm's `MFR − SFR` move is
+0.0276 [−0.0044, +0.0534]: not significant.

**The trap this exposes.** Judged on accuracy and silent-mutation robustness alone, the ablated arm
is the best model in the project (SFR 0.0304, macro-F1 0.9699 — better than the baseline). What it
did is become uniformly more rigid: SFR, CFR **and** MFR all fall significantly. Everything flips
less. `MFR − SFR` is the only metric that separates rigidity from discrimination, and had the
project reported the metric the proposal named — "SFR drops" — it would have crowned the arm whose
ablation removes the mechanism.

→ [`milestone reports/M9_ABLATION_REPORT.md`](milestone%20reports/M9_ABLATION_REPORT.md)

# M10 — Codon-position sensitivity

**Question.** Does the model weight codon positions 1–2 more than position 3, as the proposal
predicts a genetic-code-understanding model should?

**Answer: there is a positional effect, and it is not the predicted one. The analysis the proposal
requested cannot address the question at all.**

*First, the test as posed is only partly well-posed.* **`pos2_syn` does not exist for any amino
acid**: across the whole standard genetic code the only codon pair differing solely at position 2
that preserves its encoding is **TAA ↔ TGA, both stop**. "Sensitivity to a harmless edit at codon
position 2" is not measurable inside a sense codon.

**Synonymous single-nucleotide options are 95.4% position 3** (4.6% position 1, 0.01% position 2 —
residual internal stops; over all 1,888 frozen-test rows / 1,216,196 sense codons), so "flipping
edits sit at position 3" is true before it is measured. Everything is therefore reported as an
enrichment or a paired difference.

*Integrated gradients: flat, and nearly uninformative.* DNABERT-2 turned out to be a **k-mer
tokenizer** (0.2153 tokens/nt over all 1,888 test rows — 0.2154 over the valid-CDS subset — a
4,096-entry variable-length BPE, mean token **4.64 nt**), so IG cannot resolve codon position.
IG means are flat — baseline pos1/2/3 = 0.068395 / 0.068730 / 0.068545, SEMs ~0.00048; contrastive
0.046492 / 0.046606 / 0.046587 — but **95.5% of attributed nucleotides sit in a token that crosses
a codon boundary**. The flatness cannot distinguish "the model does not weight codon position" from
"the measurement cannot resolve codon position".

*Single-nucleotide probe: a floor, not a null.* 500 genes, 4 substitutions per cell: every cell
flips between **0.05% and 0.30%** of the time, for both models, every interval overlapping every
other. M3 already showed SFR is 0.0058 at ~16 nt and 0.0758 at ~97 nt, so a 1-nt probe cannot see
anything. Calling that "no positional effect" would be reading a floor as a finding.

*Multi-edit probe: the answer.* Each variant edits exactly *N* codons, all at the same codon
position and all with the same protein consequence, so **every cell changes exactly *N* nucleotides
by construction**. Full split, 4 recodings per (gene, cell), paired gene-clustered bootstrap.

N = 20, 1,344 genes, 5,384 variants per cell:

| cell | baseline | contrastive |
|---|---|---|
| pos1_syn | **0.0262** | **0.0266** |
| pos1_missense | 0.0093 | 0.0111 |
| pos2_missense | 0.0095 | 0.0117 |
| pos3_syn | 0.0080 | 0.0093 |
| pos3_missense | 0.0102 | 0.0119 |

| paired difference | baseline | contrastive |
|---|---|---|
| **pos1_syn − pos3_syn** | **+0.0182 [+0.0117, +0.0256]** | **+0.0173 [+0.0108, +0.0244]** |
| **pos1_syn − pos1_missense** | **+0.0169 [+0.0095, +0.0245]** | **+0.0154 [+0.0082, +0.0230]** |
| pos3_syn − pos3_missense | −0.0022 [−0.0059, +0.0013] | −0.0026 [−0.0063, +0.0007] |
| pos1_missense − pos2_missense | −0.0002 [−0.0037, +0.0034] | −0.0006 [−0.0037, +0.0026] |
| pos1_missense − pos3_missense | −0.0009 [−0.0043, +0.0022] | −0.0007 [−0.0043, +0.0028] |

At N = 40 (386 genes, 1,544 per cell) the same five comparisons give the same verdicts, larger:
+0.0389 [+0.0207, +0.0590] and +0.0440 [+0.0227, +0.0654] for the baseline. **All four runs — two
edit scales × two models — agree on all five comparisons.**

1. **Among protein-changing edits, codon position makes no difference at all.** All three pairwise
   missense comparisons are null in all four runs.
2. **The only positional effect is within synonymous edits: position 1 flips ~3× more than
   position 3.**
3. **The comparison that decides the interpretation is `pos1_syn − pos1_missense`, and it is
   positive.** At position 1 a **protein-identical** edit is *more* likely to change the prediction
   than a **protein-changing** one — the reverse of what understanding the genetic code would
   produce. Position-1 synonymous changes exist only for the multi-family amino acids (Leu, Ser,
   Arg, Pro, Thr, Ala, Gly, Val) and are the most selection-constrained synonymous changes in real
   genomes, so the likely mechanism is **out-of-distribution novelty, not code semantics**. That
   explanation is **untested** and offered as plausible, not as a result.
4. **Contrastive training changed positional sensitivity not at all** — every paired difference is
   within a few thousandths between the two models. The discrimination M5 and M11 established
   operates on *does this change the protein*, not on *which position did you touch*.

*Binding constraint, reported not hidden:* **517 of the 1,861 genes tried cannot supply 20
position-1 synonymous edits, and 1,477 of 1,863 cannot supply 40** — the genetic code offers
**29.4 such options per gene against 615.4 at position 3** (a 21× scarcity). By comparison only 11
genes cannot supply 40 position-3 synonymous edits. So the proposal's comparison is unavailable at
exactly the edit scale where the model is sensitive, and the genes it must drop are those with the
most position-1 opportunity. That is why the N=20 figure, not N=40, carries the claim.

→ [`milestone reports/M10_CODON_POSITION_REPORT.md`](milestone%20reports/M10_CODON_POSITION_REPORT.md)

# M11 — Embedding maps

**Question.** Does the embedding look like what we intended, before and after?

**Answer: the baseline has no synonymous/missense geometry at all; the intervention induces one.**
300 genes, p=0.3, distances in the full pooled-embedding space (the 2-D UMAP is decoration around
these numbers, not the evidence).

| model | anchor → synonymous | anchor → missense | ratio | **frac genes, missense nearer** |
|---|---|---|---|---|
| baseline | 2.1344 | 2.0343 | **0.9531** | **0.5867** |
| contrastive | 1.4966 | 3.5063 | **2.3428** | **0.0400** |

The baseline's ratio is **below 1** and for **58.7% of genes the protein-changing copy is the
nearer one** — not a weak signal in the right direction but a coin flip landing slightly wrong.
Contrastive training takes the ratio to 2.343 and the wrong-order fraction to 0.040, a **15-fold
reduction**, and moves both distances (synonymous in: 2.134 → 1.497; missense out: 2.034 → 3.506),
so it is not a purely regularising effect.

The 2.343 reproduces M5's independently computed ESR of 2.3353 on the full 1,863-gene split, which
cross-checks the 300-gene subsample.

The `frac_genes_missense_closer_than_syn` statistic is reported because a ratio of means can hide a
large minority on the wrong side — and that fraction turned out to be the finding.

→ [`milestone reports/M11_EMBEDDING_MAPS_REPORT.md`](milestone%20reports/M11_EMBEDDING_MAPS_REPORT.md)

# M12 — Case study: the codon behind a single-edit flip

**Question.** Which genes flip on one synonymous edit, what do the responsible codons look like,
and does the intervention rescue those genes?

**Answer: the fragile genes are broadly porous, nothing about their flipping edits is special, and
the intervention moves them rightward without defending them.**

M4 recorded *that* a gene flipped at distance 1 but not *which* edit, so the 20 genes were
re-searched exhaustively over every eligible single-nucleotide synonymous substitution.

**Porous, not balanced.** Across the 20 genes, **2,185 of 12,683 eligible single-nucleotide
synonymous substitutions flip the prediction: 17.23%**, averaging **109.25 flipping edits per
gene**. These are not genes balanced on a knife-edge at one unlucky codon; roughly one in six of
*every* synonymous change you can make to them changes the answer.

**Nothing distinguishes the flipping edits.** Measured against the background of all eligible edits
over the same genes — not against zero:

| property | background | flipping edits | enrichment |
|---|---|---|---|
| at codon position 3 | 0.954 | 0.949 | **×0.995** |
| transition (A↔G, C↔T) | 0.498 | 0.488 | **×0.979** |
| in first quartile of the gene | 0.250 | 0.250 | **×1.000** |
| mean local GC (±30 nt) | 0.489 | 0.491 | **+0.002** |

Four properties, all flat. This rules out the account where the baseline is fragile *because* it
mis-handles a particular class of codon — third-position wobble, transitions, the 5′ end, GC-rich
regions. There is no codon-level mechanism here. The fragility is geometric: some genes sit near
the boundary, and once there the direction of the edit is irrelevant.

**Rightward, not defended.** Flip distance of the same 20 genes under each model (budget 12):

| model | d=1 | d=2 | d=3 | d=4–8 | d=9–12 | >budget |
|---|---|---|---|---|---|---|
| baseline | **20** | 0 | 0 | 0 | 0 | 0 |
| contrastive | **1** | 0 | 2 | 8 | 5 | **4** |
| hard-positive arm | 3 | 0 | 2 | 7 | 5 | 3 |

19 of 20 stop flipping on a single edit and flipping single edits fall from 2,185 to 227 (9.6×),
but **only 4 of 20 are pushed past the budget**; the other 15 now need 3–12 edits instead of one.
A model that had learned the genetic code would show up in the `>budget` column. 4/20 is not that.
The hard arm is slightly *worse* here (3 genes still flip on one edit, against 1), matching M6.

*Caveat that constrains the contrastive row:* its 227 flipping edits come from **one gene**, so its
apparent 5′ enrichment (×1.34) and +0.071 local GC are that gene's sequence composition, not a
property of the trained model. `scripts/report_case_study.py` prints the gene count beside every
enrichment for this reason.

→ [`milestone reports/M12_CASE_STUDY_REPORT.md`](milestone%20reports/M12_CASE_STUDY_REPORT.md)

# M13 — λ and edit-rate dose-response

**Question.** Varying the contrastive weight λ and the variant edit rate p — is the published
configuration the right one, and does the effect track the objective?

**Answer: the λ ladder confirms the objective; the published p is not optimal.** All arms seed 42,
variant seed 0, τ=0.1, paired against the seed-42 baseline:

| arm | SFR | MFR | MFR − SFR | paired Δ(MFR − SFR) | CFR | macro-F1 |
|---|---|---|---|---|---|---|
| baseline | 0.0758 | 0.0597 | −0.0161 | — | 0.0565 | 0.9667 |
| λ=0.0, p=0.5, wd 0.01 | 0.1110 | 0.0524 | −0.0586 | −0.0425 [−0.0694, −0.0178] | 0.0625 | 0.9629 |
| λ=0.5, p=0.5 | 0.0373 | 0.0713 | +0.0340 | +0.0501 [+0.0171, +0.0848] | 0.0485 | 0.9672 |
| **λ=1.0, p=0.5** (published) | 0.0363 | 0.0920 | +0.0557 | +0.0718 [+0.0408, +0.1101] | 0.0614 | 0.9651 |
| λ=2.0, p=0.5 | 0.0388 | 0.0852 | +0.0465 | +0.0626 [+0.0196, +0.1094] | 0.0599 | 0.9603 |
| **λ=1.0, p=0.2** | 0.0349 | 0.1463 | **+0.1114** | +0.1275 [+0.0885, +0.1756] | 0.0718 | 0.9678 |
| λ=1.0, p=0.7 | 0.0465 | 0.0944 | +0.0479 | +0.0640 [+0.0312, +0.1002] | 0.0729 | 0.9672 |

**λ behaves as the method claims.** λ=0 sits *below* the baseline; 0.5, 1.0 and 2.0 all sit clearly
above with intervals excluding zero. The curve flattens or turns over between 1.0 and 2.0, so the
published λ is at or near the plateau.

**p=0.2 beats the published p=0.5, significantly.** Direct paired comparison against the published
arm — the only honest way to make this claim:

| metric | λ=1.0 p=0.5 | λ=1.0 p=0.2 | paired difference |
|---|---|---|---|
| **MFR − SFR** | 0.0557 | **0.1114** | **+0.0557 [+0.0367, +0.0900]** |
| MFR | 0.0920 | 0.1463 | +0.0543 [+0.0375, +0.0849] |
| SFR | 0.0363 | 0.0349 | −0.0014 [−0.0087, +0.0035] — no change |
| CFR | 0.0614 | 0.0718 | +0.0104 [+0.0030, +0.0183] — worse |

p=0.2 roughly doubles the discrimination at unchanged SFR; the cost is a significant CFR rise, so it
is not free robustness. **This is a selection failure and is reported as one:** the M5 sweep chose
p on dev loss, which is dominated by the classification term and nearly blind to `MFR − SFR` — the
sweep never measured the thing the method exists to improve. M5's published numbers stand as the
record of what was selected; this records that a later, better-targeted measurement beats it,
rather than quietly re-labelling p=0.2 as the method.

**The λ=0 anomaly and a confound I first denied.** The λ=0 arm is CE-only and should have
reproduced M2; instead SFR 0.1110 against 0.0758. My first written conclusion was that no recipe
confound existed, having compared learning rate, epochs, batch size, gradient accumulation and
warmup. **Wrong:** `ContrastiveTrainingArguments` defaults `weight_decay=0.01` while `train.py`
leaves it at the transformers default 0.0, mentioned on neither command line, so a diff of the
launch scripts cannot show it. Two arms with `WEIGHT_DECAY=0.0`:

| model | SFR | MFR | MFR − SFR | CFR | macro-F1 |
|---|---|---|---|---|---|
| M2 baseline (train.py, wd 0.0) | 0.0758 | 0.0597 | −0.0161 | 0.0565 | 0.9667 |
| λ=0.0, **wd 0.0** | 0.0847 | 0.0596 | −0.0251 | 0.0627 | 0.9662 |
| λ=0.0, wd 0.01 | 0.1110 | 0.0524 | −0.0586 | 0.0625 | 0.9629 |
| λ=1.0, **wd 0.0** | 0.0359 | 0.0861 | **+0.0502** | 0.0578 | **0.9710** |
| λ=1.0, wd 0.01 (published) | 0.0363 | 0.0920 | +0.0557 | 0.0614 | 0.9651 |

With weight decay matched, the CE-only arm nearly reproduces M2 (SFR 0.0847 vs 0.0758, macro-F1
0.9662 vs 0.9667), and the residual sits inside M8's 0.0758–0.1251 seed range — so it is seed
noise, not a further recipe difference. **And the headline is not a weight-decay artifact:**
λ=1.0 at wd 0.0 still gives +0.0502 against a matched CE-only −0.0251, and paired against the
published arm it differs on no metric (MFR − SFR −0.0055 [−0.0199, +0.0022]). Its macro-F1 of
0.9710 is the best number in the project.

→ [`milestone reports/M13_HYPERPARAMETER_REPORT.md`](milestone%20reports/M13_HYPERPARAMETER_REPORT.md)

---

# The three arms side by side

Same frozen split, same variant seeds, so arms are **paired** (`scripts/compare_arms.py`,
`results/arm_comparison_fixed.json`). Paired matters: the per-arm CIs on SFR overlap slightly and
would force an "inconclusive" verdict, while the paired interval excludes zero. Every condition
changes exactly 97.51 nucleotides at p=0.3 in every arm, verified per run.

| metric (test, p=0.3) | baseline | + contrastive | + hard positives |
|---|---|---|---|
| macro-F1 (all rows) | 0.9666 | 0.9650 | 0.9592 |
| macro-F1 (valid CDS rows) | 0.9667 | 0.9651 | 0.9608 |
| SFR (lower better) | 0.0758 | **0.0363** | 0.0435 |
| — paired Δ | — | −0.0395 [−0.0565, −0.0140] | −0.0323 [−0.0471, −0.0138] |
| SFR at p=0.05 | 0.0058 | 0.0092 — **worse** (Δ +0.0034 [+0.0004, +0.0074]) | 0.0111 — **worse** (Δ +0.0053 [+0.0004, +0.0100]) |
| MFR (higher better) | 0.0597 | **0.0920** (Δ +0.0323 [+0.0105, +0.0590]) | **0.1011** (Δ +0.0414 [+0.0193, +0.0691]) |
| CFR (random control) | 0.0565 | 0.0614 — no change | 0.0707 — no change |
| **MFR − SFR** | −0.0161 — null | **+0.0557** (Δ +0.0718 [+0.0408, +0.1101]) | **+0.0576** (Δ +0.0738 [+0.0420, +0.1136]) |
| SFR − CFR | +0.0193 | **−0.0251** (Δ −0.0444 [−0.0751, −0.0169]) | **−0.0273** (Δ −0.0466 [−0.0836, −0.0112]) |
| ESR missense/synonymous | 1.0371 | **2.3353** | 2.3236 |
| flipped within 12 edits | 0.2050 | 0.1900 (Δ −0.0150, ns) | 0.2179 (Δ +0.0129, ns) |

Against the restated success criterion — the proposal's own version ("SFR drops by at least 10
points") is arithmetically unreachable, since baseline SFR is 7.6 points total: **SFR drops
significantly** and **macro-F1 holds** at p=0.3; **MFR rises significantly**, so anti-collapse is
met by evidence rather than by absence of it; **CFR does not move**, so the gain is specific to
protein-preserving edits; and **MFR − SFR becomes significantly positive from a baseline that is a
genuine null**.

Two honest costs, both confirmed by M8: the gain is **scale-local and slightly harmful
off-scale** — at p=0.05 both arms are significantly *worse* than the baseline — and
**hard-positive mining is not separable from random positives** on any metric, having lost the one
significant advantage (worst-case flip distance) it claimed under the contaminated control.

**A note on the two macro-F1 rows**, because both appear in this project's documents: `all rows`
is over all 1,888 test rows including the 25 non-CDS controls, `valid CDS` over the 1,863 rows that
every robustness metric uses. The robustness tables in this file quote **valid CDS**; the M2 report
quotes all rows (0.9666). They differ by ≤0.16 points and never change a verdict.

## Order of work, and one correction to the plan

The request was to do M4 and M5, then M6 and M7 "which are independent of M4/M5". **M7 is
independent. M6 is not.** Hard-positive mining needs M4's search machinery to be worth doing at
all, and M5's contrastive trainer as the thing to train on the mined data. The dependencies are
M4 → M6 and M5 → M6, so the order here is M4 → M5 → M6 → M7. M6's whole purpose is the comparison
the proposal asks for — mined versus random positives — which requires M5's random-positives arm to
exist first.

---

## Corrections that changed what published numbers mean

Seven, all invisible to the code that produced them. Full detail in `history.md` and, for the
largest one, [`INVALIDATION_missense_recode.md`](INVALIDATION_missense_recode.md).

1. **Dataset nondeterminism.** `list(set(controls))` → CPython's randomised string hash. A 1.0-point
   difference in a published macro-F1 was entirely this.
2. **Embedding pooling.** `out.hidden_states[-1]` reads as "last layer", but DNABERT-2 returns a
   single `(B, L, H)` tensor, so `[-1]` selected the last *sequence in the batch*. Embeddings moved
   ~3.9 on vectors of norm ~4.4 depending on their padding partner. Reversed one M3 finding and
   raised M5's success bar. Flip rates and macro-F1 verified unaffected.
3. **`missense_recode` produced stop codons at 2.08× the edit size.** `SYNONYMS` is keyed by amino
   acid and includes `'*'`, so the "every other amino acid" pool contained all three stops — 3 of
   60 alternatives — and 95.1% of "missense" copies carried a premature stop. The MFR four reports
   quoted as genetic-code sensitivity was mostly stop codons and edit size. **This inverted the
   baseline finding, strengthened the method, and destroyed the mining arm's only advantage.**
4. **DNABERT-2 is a k-mer tokenizer**, 0.2153 tokens/nt over the frozen test split, not
   per-nucleotide. No published claim needed retracting (checked first), but it makes the proposal's
   IG request unable to answer its question, and it pins what M2/M3 described qualitatively:
   **6 of the 1,863 valid-CDS test genes exceed 512 tokens and are truncated** (517–552 tokens).
   M7's "0/400 sampled rows truncated" was a sampling miss, not a contradiction — a 400-row sample
   has ~28% chance of missing 6 rows in 1,888. NT v2 separately turned out to be k-mer at 0.171
   tokens/nt.
5. **A `weight_decay` difference between the two training scripts** — 0.01 from a dataclass default
   versus the transformers default 0.0, on neither command line. Real for the CE-only reference's
   absolute fragility; does not touch the intervention's effect.
6. **`is_transition` was inverted** — it computed transversions. `A>G` returned `False`.
   Well-formed, returned a plausible boolean, fed a reported table.
7. **`aggregate_seeds.py` silently inflated its own confidence intervals** by building its row→group
   map with `enumerate(dict)`, which yields keys: 1,863 clusters instead of 925, CI 2.8× too narrow
   — with an **identical point estimate**, so the usual "does it reproduce the known number" defence
   passed while the interval, which is the entire content of the claim, was wrong.

**The recurring shape, across all seven:** a check that confirms the **label** on a quantity rather
than the **claim** about it. "The control is size-matched" checked a name instead of a nucleotide
count. "Last layer" checked a phrase instead of a return type. "Missense control" checked a function
name instead of a stop-codon count. A test that passes for the wrong reason is worse than no test,
because it retires the suspicion.

## Contamination controls

The proposal plans four model configurations, and the danger is that a configuration gets selected
on test performance. These are enforced in code, not just stated:

- **Mining and hyperparameter selection touch `train`/`dev` only.** `mine_hard_positives.py`
  rejects `--split test` outright. `sweep_card_contrastive.sbatch` passes `--no_test_eval` to every
  run, so `test.csv` is never opened by the selection job; selection is on `dev_loss`.
- **Each model reads `test.csv` once.** `run_card_contrastive.sbatch` is the only M5 job that opens
  it, and only for the dev-selected configuration.
- **Separate output directories and result filenames per model.** M7's artifacts are all
  `nt`-prefixed so a second backbone cannot overwrite a DNABERT-2 number.
- **Checksum gate.** Every GPU job starts with `freeze_dataset.py verify` and dies in seconds if the
  split drifted, rather than after 20 minutes of compute.
- **Generator pin.** Every eval job pins `variants.py` by SHA256
  (`be47bcc1b493102f5dddd30622c64a783b2443af9fe0c3ea484929b6148116d8`) via `EXPECT_VARIANTS_SHA`, so
  generator drift cannot silently change MFR mid-comparison.
- **Edit-size guard.** `warn_on_edit_size_mismatch()` fires when two compared conditions change
  different nucleotide counts, and is tested against the historical 2.082 ratio through the shipped
  code path rather than a reimplementation of it.
- **Directory collision guard.** `run_card_contrastive.sbatch` refuses to overwrite an existing model
  directory unless `OVERWRITE=1`. Output directories derive from `NAME`, and every hyperparameter
  that changes behaviour (`NAME_SUFFIX`, `NO_DESTRUCTIVE_NEGATIVES`, `HARD_POSITIVES`,
  `WEIGHT_DECAY`) folds into it.
- Retracted artifacts are preserved under `results/retracted/` rather than deleted.

## How to read the numbers here

- **Intervals are ARO-clustered bootstraps** (2,000 resamples, 925 clusters over 1,863 valid rows),
  not row-wise. Bootstrap endpoints move by roughly ±0.0005 between runs, so M7's report quotes
  [−0.0113, +0.0356] where this file quotes the recomputed [−0.0115, +0.0352]; these are the same
  result, and neither excludes zero.
- **Paired differences are computed per row and then bootstrapped**, never as a difference of two
  separate intervals.
- **Variant seed 0 everywhere**, so arms are compared on identical recodings of identical genes.
- **Seed 42 is the published seed** for M3–M7 and M9–M13. M8 is the only multi-seed milestone, and
  it shows the baseline's absolute fragility is seed-sensitive while the arms' *differences* are not.

## Reproducing

Commands, timings and the load-bearing environment pins are in
[REPRODUCE.md](REPRODUCE.md). Test suite: `scripts/test_eval_metrics.py` (74 checks, no model
needed) and `scripts/test_variants.py` (codon-variant invariants over 500 sequences and the frozen
split). Both pass.
