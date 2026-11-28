# M1 — CARD data pipeline and codon variant generators

Date: 2026-11-27 · Commit `db23c23` · Verification: `results/CARD_M1_VERIFICATION_FROZEN.txt`

## What the proposal asked for

> Finalize data pipeline and variant generators.

Concretely: a binary antibiotic-resistance dataset built from CARD positives and
genomic negatives, plus generators for a synonymous recoding (protein preserved)
and destructive variants (protein destroyed), with the reading-frame filtering the
proposal says is required because "our method only makes sense for protein-coding
DNA."

## What was built

**Dataset builder** — `scripts/prepare_card_dataset.py`

- Positives: CARD nucleotide sequences of resistance genes, length-filtered, capped
  at 20 sequences per ARO. The cap matters: the raw CARD file is dominated by a few
  heavily-sequenced families (e.g. hundreds of near-identical beta-lactamases), and
  without the cap the model can score well by memorising a family rather than
  learning resistance.
- Negatives: protein-coding CDS from four reference genomes (*E. coli* K-12,
  *S. enterica* Typhimurium LT2, *P. aeruginosa* PAO1, *B. thuringiensis* 168),
  extracted with a GFF-driven CDS extractor so negatives are real coding sequence
  of comparable length and codon structure rather than random genomic windows. A
  random-genomic-fragment negative would have been trivially separable by length or
  GC content and would have made the classification task fake.
- 50/50 label balance per split; 8802 / 1886 / 1888 train / dev / test.

**Variant generators** — `scripts/variants.py`

| generator | edit | protein | role |
|---|---|---|---|
| `synonymous_recode(s, p, rng)` | swap ~p of recodable codons for a synonym | **identical** | positive / SFR |
| `missense_recode(s, p, rng, reference)` | same positions, same seed, same per-codon edit distance, force a *different* amino acid, never a stop | different | matched destructive control |
| `frameshift(s, rng)` | delete one interior nucleotide | ruined downstream | DFR |
| `nonsense(s, rng)` | rewrite one codon to a stop | truncated | DFR |
| `random_substitute(s, p, rng)` | random nucleotide substitutions | unconstrained | null control |

`recodable_positions()` is what makes the invariance claim exact rather than
approximate: it returns only interior codon positions that have at least one
synonym, and never the start or stop codon. Editing the start codon would change
the translation initiation site, and editing the stop would elongate the protein —
both would silently break the "same protein" guarantee that every downstream
metric rests on.

**Reading-frame audit** — `scripts/audit_card_frames.py`, run over raw CARD and
every built split.

**Invariant test suite** — `scripts/test_variants.py`, run over 500 sequences.

## Results

Raw CARD positives after the length filter (6288 sequences):

| status | n | % |
|---|---|---|
| valid CDS | 6093 | 96.9 |
| no start codon | 90 | 1.4 |
| no stop codon | 58 | 0.9 |
| not in frame | 44 | 0.7 |
| internal stop | 3 | 0.0 |

Test split: **1863 / 1888 rows are valid CDS (98.7%)**, 941 valid controls and 922
valid positives. Variant invariants over 500 sequences at p=0.3: **all hold**.

- `synonymous_recode` preserves length and the exact translated protein in every
  case.
- `missense_recode` changes the protein at every edited codon, introduces **no**
  premature stop, and changes **exactly** as many nucleotides as the synonymous
  positive it was given as `reference`. All three are asserted in
  `scripts/test_eval_metrics.py`, on both a short fixture and a realistic-length gene;
  the second and third were not tested until 2026-11-28, and their absence is why a
  control that was 95% nonsense and 2.08x oversized passed for the whole project.
  See `INVALIDATION_missense_recode.md`.
- `frameshift` deletes exactly one nucleotide and changes the protein.
- `nonsense` preserves length, introduces a stop, and shortens the protein —
  mean protein retained 39.9%.
- Median sequence length 287 codons; mean 95.0 nucleotides changed per synonymous
  recoding at p=0.3.

## Expected vs. found

Expected: a balanced binary task plus generators with provable protein invariance.
Found: that, at a higher valid-CDS rate than the proposal's own table (98.7% in the
built test split vs. the 96.9% of raw CARD entries), because the builder drops
invalid positives and the negatives are CDS-extracted rather than sequence-sampled.

The proposal reported dropping "2.3% of CARD" entries. Measured here, 3.1% of
length-filtered CARD positives are non-coding. Not a discrepancy that changes
anything — the filter is doing its job either way — but the number in this
repository's tables is the measured one.

## Deviations from the proposal

1. **`missense_recode` added; it was not in the proposal.** This is the one
   substantive change at M1, and M3 is the reason it turned out to matter. The
   proposal pairs SFR against DFR (frameshift/nonsense) as the "sensitivity" side
   of the measurement. But a synonymous recoding at p=0.3 changes ~98 nucleotides
   while a frameshift changes exactly 1 — a ~30x mismatch in edit size. A model can
   satisfy "DFR high, SFR low" purely by detecting edit *size*, which is not
   biology and not robustness. `missense_recode` is meant to be edited at the same
   codon positions under the same seed as `synonymous_recode`, so the pair differs
   *only* in whether the amino acid changes. That would make MFR − SFR an
   interpretable contrast where DFR vs. SFR is not.

   **The critique of DFR stands; the implementation that was supposed to fix it did
   not, for most of this project.** Matching the number of *codons* edited does not
   match the number of *nucleotides* edited, and excluding stop codons was never
   done — so the first version reproduced the very confound it was written to remove,
   at 2.08x, and added premature stops on top. It is now correct: the positive is
   passed in as `reference` and each edited codon is forced to the Hamming distance
   the reference used there, which is achievable 100% of the time. Ironically the
   argument that motivated the metric — that flip rates are only comparable at equal
   edit size — is exactly the argument that later invalidated it. See
   `INVALIDATION_missense_recode.md` and `M3_ROBUSTNESS_REPORT.md`.
2. **Per-ARO cap of 20 positives.** Not specified in the proposal; added after
   counting family sizes in the raw file.
3. **Negatives from four genomes rather than one.** The proposal did not specify.
   Four genera give the negative class real diversity in GC content and codon
   usage, so the model cannot solve the task by learning one organism's bias.
4. **Determinism was not originally guaranteed.** Found and fixed at M2.5; see
   `M2_5_FROZEN_DATASET_REPORT.md`.

## Reproduce

```bash
sbatch --wait scripts/verify_card_m1.sbatch        # audit + invariants, CPU
python3 scripts/test_variants.py                   # generator unit tests
```

## Known limitations

- The 1.3% of test rows that are not valid CDS are kept for classification scoring
  (they are real CARD entries) but excluded from every flip-rate denominator. Both
  denominators are reported in M3 so the choice is visible.
- Codon bias is real biology, and `synonymous_recode` samples synonyms uniformly.
  The proposal anticipates this and proposes a frozen-embedding probe for organism
  of origin and GC content to check that the contrastive model does not destroy
  useful codon-usage signal. That probe is not built; it remains open work.
