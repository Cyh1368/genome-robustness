# Robustness of Genome Language Models to Coding-Sequence Changes

## Problem definition

- **Setting:** Classify bacterial DNA coding sequences as antibiotic-resistance genes or controls. The input is a DNA sequence; the output is a binary prediction.
- **Problem:** A model can make accurate predictions on the original test set yet change its prediction when the sequence is recoded without changing its encoded protein.
- **Models and goal:** Investigate DNABERT-2-117M, with Nucleotide Transformer v2 as a second backbone. Improve DNABERT-2's consistency under protein-preserving edits while retaining classification performance and responsiveness to protein-changing edits.

## Trustworthy aspect

- **Robustness:** Measure prediction changes under random synonymous recodings and targeted synonymous edits. A synonymous edit changes DNA but preserves the encoded amino acid sequence.
- **Biologically informed evaluation:** Compare synonymous edits with matched-size missense edits, which change amino acids, and random nucleotide substitutions. A prediction flip is a change from the model's original prediction, not necessarily an error or a measured change in biological function.
- **Threat model:** The targeted search tests how easily someone with model access could find protein-preserving edits that change a prediction. It is a limited search, not a certificate that no shorter attack exists.

## Related work

Zhou et al. introduce [DNABERT-2](https://arxiv.org/abs/2306.15006), a genome foundation model trained across species that uses an efficient tokenizer and a multi-task evaluation benchmark. We fine-tune this model for resistance-gene classification and test a property that standard accuracy alone does not measure.

Dalla-Torre et al. develop the [Nucleotide Transformer](https://www.nature.com/articles/s41592-024-02523-z), a family of pretrained DNA models evaluated on several genomic prediction tasks. Its v2 model provides a second backbone for checking whether the observed sensitivity is specific to DNABERT-2.

Alcock et al. describe [CARD](https://academic.oup.com/nar/article/51/D1/D690/6764414), a curated resource combining resistance gene sequences, mutations, and an antibiotic-resistance ontology. We use CARD sequences as positive examples and bacterial coding sequences as controls.

Chen et al. introduce [SimCLR](https://proceedings.mlr.press/v119/chen20j.html), which learns representations by bringing augmented views of the same example together through a contrastive objective. Our approach adapts this idea to DNA using protein-preserving positive examples and protein-changing negative examples.

[Adversarial Examples for DNA Classification](https://arxiv.org/abs/2409.19788) studies attacks against DNA sequence classifiers and reports that DNA language model classifiers can be vulnerable. Our evaluation focuses on synonymous edits and compares random perturbations with a targeted search.

Sauna and Kimchi-Sarfaty review [effects of synonymous mutations](https://www.nature.com/articles/nrg3051), including changes to RNA processing, expression, and protein function. Their work motivates a key qualification: preserving the amino acid sequence does not guarantee that a mutation preserves resistance in a living organism.

## Proposed approach

- **Data and perturbations:** Build a balanced binary dataset from CARD resistance genes and coding sequences from four bacterial reference genomes. Generate synonymous positives and matched missense negatives using the genetic code. The corrected missense generator avoids premature stop codons and matches the synonymous edit size.
- **Algorithm:** Fine-tune DNABERT-2 with classification loss plus a weighted InfoNCE contrastive loss: `L = L_classification + λ L_contrastive`. For each original sequence, the contrastive objective draws its synonymous variant closer in representation space and distinguishes it from missense variants and other sequences in the batch.
- **Training:** Start from pretrained DNABERT-2, use attention-masked mean pooling for representations, and train on the frozen training split. Invalid coding sequences still contribute to classification but are excluded from contrastive loss. Select the configuration using development classification loss; the selected values are λ = 1.0, training recoding fraction 0.5, and temperature 0.1.
- **Contribution:** This is a new evaluation and fine-tuning setting for this project, not a new foundation-model architecture. The method combines coding-aware augmentations, matched edit controls, and a targeted synonymous search. We also evaluate a variant that mines difficult synonymous positives and an ablation that removes missense negatives.

## Experiments

### Dataset and evaluation

- **Frozen dataset:** 12,576 total examples, balanced between positive and control labels in each split. Train: 8,802 examples, median length 861 nucleotides; development: 1,886, median 864; test: 1,888, median 861. Of the test examples, 1,863 have valid coding sequences for the robustness evaluation. See the [dataset manifest](results/dataset_manifest_card_amr_binary_v1.json).
- **Baselines:** Standard classification-only DNABERT-2 on the same frozen split is the main baseline. Fine-tuned Nucleotide Transformer v2 is a second-backbone comparison, not a contrastively trained model.
- **Metrics:** Macro-F1 measures classification on unedited test examples. Synonymous flip rate (SFR) is the fraction of recoded variants whose predictions differ from their original sequences; missense flip rate (MFR) is defined similarly. The difference MFR minus SFR measures differential sensitivity to the two perturbations, not proven biological understanding. We also report the share of genes flipped by a limited greedy search within 12 synonymous edits.
- **Protocol:** At each tested rate, generate five variants per valid coding sequence. At test recoding fraction `p = 0.3`, variants change an average of about 98 nucleotides, with edit sizes matched across controls. Paired comparisons use 2,000 cluster-bootstrap resamples grouped by resistance ontology term or source genome. The selected model was evaluated across three training seeds.

### Numerical results

The table shows the main seed-42 comparison on the test set. Rates are fractions, and lower SFR is better. Macro-F1 uses all 1,888 test examples; flip rates use the 1,863 valid coding sequences.

| Model | Macro-F1 | SFR, p = 0.3 | MFR, p = 0.3 | MFR − SFR |
| --- | ---: | ---: | ---: | ---: |
| DNABERT-2, classification baseline | 0.9666 | 0.0758 | 0.0597 | -0.0161 |
| DNABERT-2, contrastive training | 0.9650 | 0.0363 | 0.0920 | +0.0557 |
| Contrastive, without missense negatives | 0.9699 | 0.0304 | 0.0419 | +0.0115 |

- The paired SFR change from baseline to contrastive training is **-0.0395**, with a 95% confidence interval of **[-0.0565, -0.0140]**. The paired change in MFR minus SFR is **+0.0718**, with a 95% interval of **[+0.0408, +0.1101]**. SFR decreased and the gap increased in all three training seeds. [Corrected results](milestone%20reports/M5_CONTRASTIVE_REPORT.md); [seed results](milestone%20reports/M8_SEED_REPLICATES_REPORT.md).
- Nucleotide Transformer v2 had SFR **0.0772** at `p = 0.3`, close to DNABERT-2's **0.0758**. Its corrected MFR was **0.0832**, illustrating that the two models differ in their responses to protein-changing edits. [Correction and comparison](INVALIDATION_missense_recode.md).
- Greedy search flipped the baseline prediction for **20.5%** of genes within 12 synonymous edits, compared with **0.75%** after 12 random synonymous edits. The search sampled candidates rather than examining every possible edit. Contrastive training did not show a consistent improvement in this targeted measure across the three seeds. [Project findings](readme.md).

### Ablation and analysis

- **Remove missense negatives:** SFR falls further to 0.0304, but MFR also falls to 0.0419. The resulting MFR minus SFR gap is 0.0115, versus 0.0557 with negatives. Thus, lower SFR alone can hide a general reduction in prediction changes. [Ablation results](results/ablation_vs_contrastive.json).
- **Training recoding fraction:** In a single-seed test analysis, reducing the training fraction from 0.5 to 0.2 increased MFR minus SFR from **0.0557 to 0.1114**. This was examined after development-loss selection and needs confirmation on new data and additional seeds. [Dose analysis](results/dose_vs_published.json).
- **Edit scale and hard positives:** The robustness gain at `p = 0.3` did not generalize uniformly: at `p = 0.05`, both trained arms were more sensitive than the baseline. Mining difficult positives did not establish a reliable targeted-search benefit over random positives. [Project findings](readme.md).

## Conclusion and limitations

- Contrastive fine-tuning reduced prediction flips under the tested random synonymous recodings while keeping macro-F1 close to the baseline. Matched missense negatives helped create a larger difference between responses to synonymous and missense variants.
- The result does not establish biological function: synonymous variants can affect expression, and missense variants do not necessarily destroy resistance. There was no experimental validation of edited sequences.
- The dataset is balanced and drawn from a limited set of sources. Related alleles can appear across splits, so performance may overstate generalization to new gene families or organisms. Only one task was studied; some long sequences were truncated.
- Robustness depends on edit rate and attack method. The targeted search is incomplete, the negative-removal and dose analyses use one seed, and selecting models using development classification loss does not directly optimize robustness.
- An earlier missense generator introduced stop codons and mismatched edit sizes. Those results were retracted; the numbers here use the corrected control and retrained model. See the [invalidation report](INVALIDATION_missense_recode.md).
