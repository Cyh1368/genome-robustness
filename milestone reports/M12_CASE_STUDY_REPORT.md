# M12 — Case study: the codon behind a single-edit flip

## What the proposal asked for

> Examine genes where a single synonymous substitution flips the baseline prediction but
> not our model's, and inspect the edited codon.

## Why this needed a new run rather than a re-read of M4

`results/flip_distance_dnabert2_card_test.json` records **that** a gene flipped at distance
1, but the greedy DeepFool-style search reports the distance it reached, not the
substitution that got there. The edited codon — the thing the proposal asks to inspect —
was not stored. So `scripts/case_study_single_edit.py` re-searches just those genes
exhaustively: every eligible single-nucleotide synonymous substitution is tried, and the
ones that actually flip the prediction are characterised.

This is a strictly finer statistic than M4's. M4 asked "what is the cheapest edit that
flips this gene"; this asks "what fraction of *all* possible single synonymous edits flip
it, and what do they have in common".

## Result 1 — the fragile genes are not delicately balanced, they are broadly porous

Across the 20 genes, **2,185 of 12,683 eligible single-nucleotide synonymous substitutions
flip the prediction: 17.2%**, averaging **109 flipping edits per gene**.

That number changes the character of M4's finding. "20 genes flip from a single edit"
sounds like 20 genes sitting on a knife-edge at one unlucky position. What is actually
true is that these genes have no local neighbourhood at all: roughly one in six of *every*
synonymous change you could make to them changes the prediction. These are not genes the
model mis-handles at a specific codon; they are genes whose anchor sits close to the
decision boundary in every direction the genetic code permits.

## Result 2 — nothing about the flipping edits distinguishes them from any other synonymous edit

Every candidate confound was measured against the **background** of all eligible edits over
the same genes, not against zero. Reading a raw fraction here would have produced a
discovery out of a null: 95.4% of all eligible synonymous single-nucleotide edits sit at
codon position 3, so "flipping edits are mostly at position 3" was true before it was
measured.

| property | background | flipping edits | enrichment |
|---|---|---|---|
| at codon position 3 | 0.954 | 0.949 | **×1.00** |
| transition (A↔G, C↔T) | 0.498 | 0.488 | **×0.98** |
| in first quartile of the gene | 0.250 | 0.250 | **×1.00** |
| mean local GC (±30 nt) | 0.489 | 0.491 | **+0.002** |

Four properties, all flat. The edits that flip these genes are a uniform random sample of
the edits available to them.

This is a negative result and it is the most useful thing in the milestone. It rules out
the account in which the baseline is fragile *because* it mis-handles some particular class
of codon — third-position wobble, transitions, the 5′ end, GC-rich regions. There is no
codon-level mechanism to find here. The fragility is geometric: some genes happen to sit
near the boundary, and once there the direction of the edit is irrelevant.

Most frequent flipping substitutions (baseline): `ATC>ATT` 42, `CTG>CTT` 40, `ATC>ATA` 40,
`TTG>CTG` 38, `GGC>GGA` 36. These are the most *abundant* codons in the coding sequences,
which is what a uniform sample predicts.

## Result 3 — the intervention moves these genes rightward; it does not make them immune

Flip distance of the same 20 genes under each model (search budget 12; `>budget` means the
greedy search never flipped the gene in 12 edits):

| model | d=1 | d=2 | d=3 | d=4–8 | d=9–12 | >budget |
|---|---|---|---|---|---|---|
| baseline | **20** | 0 | 0 | 0 | 0 | 0 |
| contrastive | **1** | 0 | 2 | 8 | 5 | **4** |
| hard-positive arm | 3 | 0 | 2 | 7 | 5 | 3 |

19 of the 20 stop flipping on a single edit, and the single-edit flip count drops from 2,185
to 227 edits — a 9.6× reduction. But only **4 of 20** are pushed past the budget entirely.
The other 15 are not defended, they are relocated: they now need 3 to 12 edits instead of
one.

The proposal's hypothesis is that contrastive training teaches the model to treat
synonymous changes as equivalent. A model that had done that would show up in the
`>budget` column. Four out of twenty is not that. What the data support is weaker and more
specific: **contrastive training increases the number of silent edits required, without
removing the genes that are close to the boundary.** The distance distribution shifts; the
tail persists.

The hard-positive arm is slightly *worse* than plain contrastive here (3 genes still flip
on one edit, against 1), which is the same direction as M6's corrected conclusion that
mining adds nothing over random positives.

## Caveats that constrain how far this can be read

- **n = 20 genes, selected as the extreme tail.** These are by construction the most fragile
  genes in the test split. Nothing here says anything about the other 1,843.
- **The contrastive arm's enrichment row is one gene.** 227 flipping edits come from
  `genes_with_at_least_one_single_synonymous_flip = 1`. Its apparent 5′-quartile enrichment
  (×1.34) and +0.071 local GC are that one gene's sequence composition, not a property of
  the trained model. `scripts/report_case_study.py` prints the gene count next to every
  enrichment for this reason; the baseline row (20 genes) is interpretable and the
  contrastive row is not.
- **Budget 12 right-censors.** "Past the budget" is not "immune"; M4 established that 79.5%
  of rows are censored at this budget overall.
- **The exhaustive enumeration is not M4's metric.** It counts flipping edits over the
  single-edit neighbourhood; M4 reports the greedy minimum. They agree on which genes are
  fragile (both give 20 at distance 1) and are not interchangeable elsewhere.
- The baseline flip JSON predates the `missense_recode` correction and is used unchanged on
  the grounds in `INVALIDATION_missense_recode.md`: the flip search explores only
  synonymous edits and never calls `missense_recode`.

## Reproducing

```sh
sbatch scripts/run_m12_case_study.sbatch          # GPU: exhaustive re-search
python scripts/report_case_study.py \
    --flip baseline=results/flip_distance_dnabert2_card_test.json \
    --flip contrastive=results/flip_distance_contrastive_fixed.json \
    --flip hard=results/flip_distance_hard_fixed.json
```

The second command is CPU-only and regenerates every table above, because a table in a
report that no script can regenerate is not evidence — that is how M6 came to quote a
paired flip-distance CI nothing could reproduce.

## One bug caught in this milestone's code

`is_transition` was written as `(a in PURINES) != (b in PURINES)`, which is True exactly
when a change *crosses* the purine/pyrimidine boundary — a transversion, the complement of
what the name claims. `A>G` returned `False`. The function was otherwise well-formed and
returned a plausible boolean, and fed the "transitions" row of the table above; an inverted
predicate does not raise, it reports the complement and looks like a finding. Caught only
because a three-case sanity print went into the throwaway check script. Now fixed and
pinned by tests in `scripts/test_eval_metrics.py`.
