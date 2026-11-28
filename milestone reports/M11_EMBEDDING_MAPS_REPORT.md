# M11 — UMAP of genes with their variants, before and after

## What the proposal asked for

> Plot UMAP projections of all genes alongside synonymous and destructive variants (before
> and after fine-tuning) to see if the embedding is doing what we intended.

## Why this milestone ships a number next to the picture

A UMAP plot is a 2-D rendering produced by an algorithm with a random initialisation and a
neighbourhood graph. It is very good at making structure visible and equally capable of making
structure that is not there look present. So every quantity below is computed in the **full
embedding space**, and the figure is decoration around those numbers rather than the evidence
itself.

The statistic that matters most is not the ratio of mean distances. It is
**`frac_genes_missense_closer_than_syn`**: for what fraction of genes is the protein-changing
copy *nearer* to the anchor than the protein-identical copy? A ratio of means can hide a large
minority sitting on the wrong side; this cannot, and it is the number that turns out to carry
the result.

Variants are derived from `(variant_seed, row, p)` and not from the model, so both panels show
**the same genes under the same recodings**, seen through two models. That is the only reason
a before/after picture means anything. UMAP's `random_state` is fixed and the 2-D coordinates
are written to `figures/embedding_umap.coords.npz`, so the figure can be redrawn and checked
without refitting.

The destructive side is `missense_recode` with `reference=` passed the synonymous variant, so
it changes exactly the same number of nucleotides at the same codon positions and introduces
no stop codons. Frameshift and nonsense were not used here: a frameshift changes one nucleotide
and destroys the frame, so anchor→frameshift measures edit magnitude and damage together.

## Result

300 genes, p=0.3, distances in the full 768-dimensional pooled-embedding space.

| model | anchor → synonymous | anchor → missense | ratio | **frac genes, missense closer** |
|---|---|---|---|---|
| baseline | 2.134 | 2.034 | **0.953** | **0.587** |
| contrastive | 1.497 | 3.506 | **2.343** | **0.040** |

**The baseline has no synonymous/missense geometry at all.** Its ratio is below 1 — protein-
changing recodings sit marginally *closer* to the anchor than protein-identical ones — and for
**58.7% of genes** the missense copy is the nearer one. That is not a weak signal in the right
direction; it is a coin flip that lands slightly the wrong way.

**Contrastive training creates the geometry rather than sharpening it.** The ratio goes from
0.953 to 2.343, and the fraction of genes with the wrong ordering falls from 0.587 to 0.040 —
a 15-fold reduction. Both distances move: anchor→synonymous *falls* (2.134 → 1.497) while
anchor→missense *rises* (2.034 → 3.506). The intervention pulls silent copies in and pushes
damaging copies out, which is the intended picture and is not what a purely regularising effect
would produce.

The 2.343 here reproduces M5's independently computed ESR of 2.335 on the full 1,863-gene split,
which is a useful cross-check that the 300-gene subsample is not doing anything strange.

## How this relates to the corrected M3/M5 story

M3 established that the baseline shows no genetic-code discrimination (`MFR − SFR` a null,
ESR 1.037). M11 is the geometric version of the same fact, and it is more vivid: the baseline
embedding does not merely fail to separate the two kinds of edit on average, it fails on more
than half of individual genes.

That makes M5's claim stronger and more specific than "contrastive training sharpens an
existing distinction". There was nothing to sharpen. The distinction is induced.

## Reproducing

```sh
sbatch scripts/run_m10b_multi_m11.sbatch      # runs M11 after the multi-edit probe
python scripts/embedding_maps.py \
  --model baseline=outputs/card_amr_binary_dnabert2 \
  --model contrastive=outputs/contrastive_lam1.0_p0.5_tau0.1 \
  --n-genes 300 --p 0.3 \
  --fig figures/embedding_umap.png --out results/embedding_maps.json
```

Outputs: `figures/embedding_umap.png`, `figures/embedding_umap.coords.npz`,
`results/embedding_maps.json`.

## Caveats

- **300 genes, not all 1,863.** Chosen so the UMAP stays readable. The ratio agrees with the
  full-split ESR to within 0.4%, so the subsample is representative on the headline quantity,
  but the figure itself is a sample.
- **UMAP's neighbourhood parameters** (`n_neighbors=15`, `min_dist=0.1`) affect the picture's
  appearance and are arbitrary in the way all such choices are. This is a second reason the
  numbers above, not the plot, are the finding.
- **Single seed.** M8 showed the arms' *differences* are stable across seeds even though the
  baseline's absolute fragility is not, so this is unlikely to be seed-sensitive — but it was
  not checked.
- The script falls back to PCA if `umap-learn` is absent and records which was used, so a
  missing dependency changes the figure's method visibly rather than silently.
