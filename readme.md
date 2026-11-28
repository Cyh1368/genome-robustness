# Contrastive Robustness for Genome Language Models

DNA is a string of nucleotides A, C, T and G. Nucleotide triplets are called \textit{codons}, most of which correspond to an amino acid, the fundamental element of proteins. There are 64 different codons; however, they only make 20 distinct types of amino acids. Because some codons make the same amino acid, it may be harmless to modify a nucleotide in a DNA sequence if the final protein turns out to be identical.

Genome Language Models (gLMs) such as DNABERT-2 are transformers pretrained on DNA sequences. They can be fine-tuned for downstream tasks, such as classifying what DNA sequences lead to antibiotic-resistant proteins, and which do not.

Our goal for this project is to identify whether existing gLMs are robust to input nucleotide modifications in the task of classifying for antibacterial resistance. DNABERT-2 and the Nucleotide Transformer will be our baselines. Because we know which codons have synonyms and which do not, we could cheaply create a variety of input sequences.

## Status and reproduction

M1 (CARD pipeline + variant generators), M2 (DNABERT-2 baseline, macro-F1
0.9666 on the frozen split) and M3 (robustness harness and baseline fragility)
are complete, and M2.5 froze the canonical dataset after a nondeterminism bug was
found in the split builder. See [REPRODUCE.md](REPRODUCE.md) for the commands,
measured timings and the environment pins that are load-bearing.

| Milestone | What | Where |
| --- | --- | --- |
| M1 | CARD data pipeline + codon variant generators | `scripts/prepare_card_dataset.py`, `scripts/variants.py` |
| M2 | DNABERT-2 baseline, macro-F1 0.9666 | `results/CARD_DNABERT2_REPORT.md` |
| M2.5 | Frozen canonical split (SHA256 manifest) | `results/dataset_manifest_card_amr_binary_v1.json` |
| M3 | Baseline fragility: SFR / MFR / DFR / embedding shift | `results/CARD_ROBUSTNESS_REPORT.md` |

**M3 headline:** the baseline does not use the genetic code. At matched codon
positions and edit size, a protein-changing edit moves the pooled representation
no more than a protein-preserving one (ratio 0.979). The proposal's success
criterion -- "SFR drops by at least 10 points" -- is unreachable, because
baseline SFR is only 7.6% at its largest; it should be restated in terms of
`MFR - SFR` and the embedding shift ratio.

M4 (minimum flip distance) and M5 (contrastive fine-tuning) are not implemented.
MEGARes and the Nucleotide Transformer baseline are out of scope for now.