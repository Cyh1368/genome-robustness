# M10 — Does the model weight codon positions 1–2 more than position 3?

## What the proposal asked for

> Compute integrated gradients across nucleotide positions to see where the model is actually
> looking. A model that truly understands the genetic code should, in theory, weight the first
> two positions of the codon more than the third.

Three measurements, because the one named is the one that cannot work, and the question is
worth answering anyway.

## First: the test as posed is only partly well-posed

Two structural facts, established by enumeration before any model ran.

**`pos2_syn` does not exist for any amino acid.** Across the whole standard genetic code there are
exactly **two** codon pairs differing only at position 2 that encode the same thing: **TAA ↔ TGA,
both stop**. "Sensitivity to a harmless edit at codon position 2" is therefore not a measurable
quantity inside a sense codon; the only place it occurs is a gene's terminal stop codon. The
proposal's "first two positions versus the third" cannot be run as stated: the fully specified
comparison is missense across all three positions, and synonymous can be compared only between
positions 1 and 3. `scripts/codon_position_probe.py` records that cell as empty with a reason
rather than dropping it — a table that quietly omitted it would let a reader think it was
merely unmeasured.

**Synonymous single-nucleotide options are 95.4% position 3** (4.6% position 1, 0.01% position 2 —
residual internal stops; measured over all 1,888 frozen-test rows, 1,216,196 sense codons; the
50-gene probe subset gives 95.7/4.3). So "flipping edits sit at position 3" is true before it is
measured. Everything below is expressed as an enrichment or a paired difference for that reason.

## Measurement 1: integrated gradients — flat, and nearly uninformative

DNABERT-2 turned out to be a **k-mer tokenizer**, not per-nucleotide: **0.2153 tokens/nt** measured
over all 1,888 frozen-test rows (0.2154 over the valid-CDS subset; the per-artifact samples give
0.2078 on the 40-gene IG sample and 0.2153 on the 500-gene probe sample), a 4096-entry
variable-length BPE with mean token **4.64 nt**, identical for the base and fine-tuned models.
`ATGGCTTTTAAG` → `['ATG', 'GCTTTTAA', 'G']`.

IG magnitudes are flat across codon positions — baseline pos1/pos2/pos3 = 0.068395 / 0.068730 /
0.068545 with SEMs of ~0.00048; the contrastive arm likewise at 0.046492 / 0.046606 / 0.046587.

**But this flatness should not be believed.** `frac_nts_in_codon_boundary_crossing_tokens` =
**0.955**: 95.5% of attributed nucleotides sit inside a token that spans a codon boundary. A
mean token covers 4.7 nucleotides, so most codon positions share their attribution value with a
neighbouring codon. Attribution is spread evenly across each token's nucleotides, which
conserves the total and states plainly that nothing inside a token is resolved; assigning a
token's magnitude to its first nucleotide would invent single-nucleotide precision the model
does not have.

So the honest statement is: **the proposal's requested analysis cannot answer its question with
this tokenizer.** The flatness cannot distinguish "the model does not weight codon position"
from "the measurement cannot resolve codon position".

Two implementation obstacles found on the way, both in DNABERT-2's custom code:
`BERTModel.forward` validates `inputs_embeds` and then calls `self.embeddings(input_ids,
token_type_ids, position_ids)` without forwarding it, so the kwarg is accepted, checked and
silently dropped (the resulting error also misnames the parameter). Worked around with a
forward hook that swaps the embedding module's output, running the model's completely normal
path and patching no model code. And there is no CPU path at all — the flash-attention
implementation asserts `q.is_cuda` — so IG could not be smoke-tested locally before the GPU run.

## Measurement 2: single-nucleotide substitutions — a floor, not a null

500 genes, 4 substitutions per cell, every cell changing exactly one nucleotide:

| cell | baseline flip rate | contrastive |
|---|---|---|
| pos1_syn | 0.0010 | 0.0030 |
| pos2_syn | — (impossible) | — (impossible) |
| pos3_syn | 0.0010 | 0.0005 |
| pos1_missense | 0.0010 | 0.0015 |
| pos2_missense | 0.0010 | 0.0015 |
| pos3_missense | 0.0010 | 0.0030 |

Everything is between 0.05% and 0.30% and every interval overlaps every other. **This is not a
null result about codon position; it is a measurement below the model's sensitivity
threshold.** M3 already showed SFR is 0.0058 at ~16 nt of edits and 0.0758 at ~97 nt, so a probe
at 1 nt cannot see anything. Reporting "no codon-position effect" from this table would be
reading a floor as a finding.

## Measurement 3: position-restricted multi-edit recodings — the answer

Each variant edits exactly *N* codons, every edit at the same codon position and with the same
protein consequence. **Every cell therefore changes exactly *N* nucleotides by construction** —
size-matched without needing a correction, which is the property the whole correction cycle in
this project was about. Verified on 300 frozen-test genes: exactly *N* nucleotides changed,
length preserved, every edited codon has the protein class its cell claims.

A gene enters only if **all** cells are feasible for it, so the rare cells are not measured on a
different, systematically longer gene set than the common ones. Full split, 4 independent
recodings per (gene, cell), paired gene-clustered bootstrap.

### N = 20 edits, 1,344 genes, 5,384 variants per cell

| cell | baseline | contrastive |
|---|---|---|
| pos1_syn | **0.0262 ±0.0043** | **0.0266 ±0.0043** |
| pos1_missense | 0.0093 ±0.0026 | 0.0111 ±0.0028 |
| pos2_missense | 0.0095 ±0.0026 | 0.0117 ±0.0029 |
| pos3_syn | 0.0080 ±0.0024 | 0.0093 ±0.0026 |
| pos3_missense | 0.0102 ±0.0027 | 0.0119 ±0.0029 |

| paired difference (gene-clustered, 2000 resamples) | baseline | contrastive |
|---|---|---|
| **pos1_syn − pos3_syn** | **+0.0182 [+0.0117, +0.0256]** | **+0.0173 [+0.0108, +0.0244]** |
| **pos1_syn − pos1_missense** | **+0.0169 [+0.0095, +0.0245]** | **+0.0154 [+0.0082, +0.0230]** |
| pos3_syn − pos3_missense | −0.0022 [−0.0059, +0.0013] | −0.0026 [−0.0063, +0.0007] |
| pos1_missense − pos2_missense | −0.0002 [−0.0037, +0.0034] | −0.0006 [−0.0037, +0.0026] |
| pos1_missense − pos3_missense | −0.0009 [−0.0043, +0.0022] | −0.0007 [−0.0043, +0.0028] |

At N = 40 (386 genes, 1,544 per cell) the same five comparisons give the same verdicts, with the
two significant ones larger: +0.0389 [+0.0207, +0.0590] and +0.0440 [+0.0227, +0.0654] for the
baseline. **All four runs — two edit scales × two models — agree on all five comparisons.**

## Reading

**There is a codon-position effect, and it is not the one the proposal predicted.**

1. **Among protein-changing edits, codon position makes no difference at all.** All three
   pairwise missense comparisons are null in all four runs. Position 1, 2 and 3 are
   indistinguishable when the edit changes the amino acid.

2. **The only positional effect that exists is within synonymous edits: position 1 flips about
   3× more than position 3.** Superficially this matches "the model weights positions 1–2 more".

3. **The comparison that decides the interpretation is `pos1_syn − pos1_missense`, and it is
   positive.** At codon position 1, a **protein-identical** edit is *more* likely to change the
   prediction than a **protein-changing** edit. A model that understood the genetic code should
   show the opposite ordering. What it shows is that position-1 synonymous changes are
   unusually disruptive *as sequence changes*, not that the model cares about the code.

   The likely mechanism is distributional rather than semantic: position-1 synonymous options
   exist only for the amino acids with multi-family boxes (Leu, Ser, Arg, Pro, Thr, Ala, Gly,
   Val), they are the most strongly selection-constrained synonymous changes in real genomes,
   and so they produce the most out-of-distribution sequences. The model is detecting novelty,
   not reading the code. **That explanation was not tested here** — it is offered as the
   plausible one, not as a result.

4. **Contrastive training did not change positional sensitivity at all.** Every paired
   difference is within a few thousandths between the two models. The discrimination M5 and M11
   established operates on *"does this change the protein"*, not on *which nucleotide position
   you touched*. That is a clean scope limit on the method, and it is the most useful thing this
   milestone contributes.

## Reproducing

```sh
sbatch scripts/run_m10_m11_gpu.sbatch      # single-edit probe + IG
sbatch scripts/run_m10c_power.sbatch       # multi-edit probe + paired tests
```

## Caveats

- **`pos1_syn` feasibility is the binding constraint** and it is reported, not hidden: **517 of the
  1,861 genes tried cannot supply 20 position-1 synonymous edits, and 1,477 of 1,863 cannot supply
  40** — against only 11 genes unable to supply 40 position-3 edits. Measured over the frozen test
  split the code offers **29.4 position-1 synonymous options per gene versus 615.4 at position 3**,
  a 21× scarcity. The N=40 comparison therefore rests on 386 genes, a biased subset of longer
  sequences. **N=20 with 1,344 genes is the primary result.**
- **Absolute flip rates are low** (0.8%–2.6% at 20 edits) against M3's 7.6% at ~97 edits. The
  probe is measuring the lower tail of the dose-response, where effects are small in absolute
  terms even when statistically solid.
- **The out-of-distribution explanation for finding 3 is untested.** Separating it from genuine
  positional weighting would need either frequency-matched synonymous edits or a model trained
  on shuffled-codon controls, neither of which exists here.
- **Single seed.** M8 showed the arms' *differences* are seed-stable, and the four-run agreement
  here is across edit scales and models rather than across seeds.
- A reporting bug found in this script: the pairs loop looked cells up by display name in a
  tuple-keyed dict, so it did nothing and still wrote an empty `_paired` key that looked like a
  completed analysis. Also `n_genes` counted variants. Both fixed; the numbers above are from
  the corrected run.
