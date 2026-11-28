# History.md

=====

[2026-11-28 04:05:00]
Milestone M2.5: found and fixed a dataset reproducibility bug, then froze the canonical split.

- Investigating the ~1 point macro-F1 gap from the M2 re-run turned up the real cause: `prepare_card_dataset.py` built the control pool with `list(set(controls))`, and Python's default hash randomization makes set iteration order vary per process. That order feeds `rng.shuffle(controls)` and then the ARO split, so the split was redrawn every run.
- Measured it: two runs of the same script on the same cached raw input produced identically sized test splits sharing only 204 of 1886 distinct sequences (~11%). The earlier "exact match" check passed because it compared split sizes, which are fixed by the CARD counts and prove nothing on their own.
- Corrected the writeups. The M2 re-run was not "within run-to-run variance"; it was measured on a test set ~89% different from the reference one, so that comparison was meaningless.
- Fixed the builder to sort where it iterated a set, in both `card_positives` and `genome_controls`, and added `scripts/verify_dataset_determinism.sbatch` as a regression test. It now reports byte-identical splits across `PYTHONHASHSEED=1` and `7`, same row order.
- Added `scripts/freeze_dataset.py`: freezes a split, writes a tarball, and records SHA256s plus row/class/base statistics and raw-input provenance in a committed manifest. `verify` mode checks them.
- Froze the canonical split as `data/frozen/card_amr_binary_v1` (manifest `results/dataset_manifest_card_amr_binary_v1.json`); test split is 1888 rows, 944 positives, 1863 valid CDS, 941 distinct ARO groups.
- Added `--reuse <dir>` to the builder so downstream jobs copy a frozen split instead of redrawing one, and pointed the training, M1-verification and evaluation jobs at the frozen directory. Training and evaluation now verify the checksums before spending GPU time.
- Added `scripts/build_split_metadata.py` plus its sbatch wrapper, writing `split.meta.csv` sidecars (row, label, ARO-or-genome group, length, valid-CDS). Sidecars rather than extra CSV columns, because DNABERT-2's `train.py` reads a 3-column CSV as sequence-pair classification.
- Preserved the pre-freeze draw under `data/card_amr_binary_pre_freeze/` and renamed the superseded artifacts with a `PREFREEZE` marker instead of deleting them.
- Re-running M1 verification on the frozen split: 1863/1888 valid CDS, all variant-generator invariants hold.
- Re-baselining M2 on the frozen split is queued; all GPU partitions were fully subscribed at the time of writing.
=====

[2026-11-28 03:20:00]
Rebuilt the whole environment from a bare clone and re-ran milestones M1 and M2 end to end.

- Rebuilt the toolchain from scratch: `.venv` (5.5 GB, Python 3.9, torch 2.5.1+cu124), the DNABERT-2-117M weights (448 MB HF cache), and a pinned `MAGICS-LAB/DNABERT_2` checkout at `f25bed9`. The old `DNABERT/DNABERT_2` URL is a 404; the project now documents the moved org and pins the commit.
- Added `requirements.txt`, `scripts/bootstrap_env.sbatch`, `scripts/verify_card_m1.sbatch` and `scripts/patch_dnabert2_attention.sh`, and moved the flash-attention workaround out of the inline GPU script into an idempotent patch script.
- Fixed three environment bugs found by re-running: setuptools >= 81 dropped `pkg_resources` and breaks `import accelerate`; pyarrow >= 17 removed `PyExtensionType` and breaks `import evaluate` through `datasets` 2.12.0; and `numpy` must stay on 1.24.4 for scikit-learn 1.2.2. All three are now pinned with the reason recorded.
- Fixed the two audit scripts, which still pointed at the old `data/raw` and `data/processed` paths and could not run against the pipeline's actual output directories.
- Milestone M1 reproduced exactly: 4,401 / 943 / 944 CARD positives with balanced controls, and all variant-generator invariants hold on 500 sampled test sequences. 96.9% of the 6,288 length-filtered CARD positives are valid coding sequences.
- Milestone M2 reproduced within run-to-run variance: accuracy 0.9460, macro F1 0.9459, Matthews correlation 0.8930 in 5 minutes 15 seconds on one H100, versus 0.9566 / 0.9565 / 0.9145 in 10 minutes 22 seconds on the reference A5000 run. The same `checkpoint-600` was selected at epoch 2.18.
- Established why the model result is not bit-identical: `prepare_card_dataset.py` shuffles the control pool before the ARO terms on one shared RNG, so split membership depends on the control count even though the split sizes are fixed by the CARD counts.
- Added `REPRODUCE.md` with the measured download sizes, timings, queue estimates and the load-bearing pins, and recorded the known gaps: the proposal's figures and `references.bib` are missing from the repo, the MEGARes side of the proposal table has no pipeline, and milestone M3 has no evaluation code yet.
- Added `.gitignore` rules for `.venv/`, `data/`, `outputs/`, `logs/`, `.cache/` and `DNABERT_2/`, which were previously untracked but unignored.
=====

[2026-11-06 16:59:33]
Reported the completed CARD DNABERT-2 fine-tuning run and verified its saved model and test metrics.

- Fine-tuning job 32221728 completed successfully with exit code 0 in 10 minutes 22 seconds on one A5000 GPU.
- The run trained for five epochs over 8,802 examples and completed 1,375 optimizer steps.
- The selected best checkpoint was checkpoint-600, based on the lowest validation loss of 0.1875.
- Final test results were accuracy 0.9566, macro F1 0.9565, precision 0.9580, recall 0.9566, and Matthews correlation 0.9145.
- The final model and evaluation JSON are saved under outputs/card_amr_binary_dnabert2; no active job from this run remains.
=====

[2026-11-06 17:02:23]
Saved the detailed CARD DNABERT-2 methodology and results locally and committed the report artifacts.

- Added CARD_DNABERT2_REPORT.md with data provenance, split rules, training settings, troubleshooting, and reproducibility instructions.
- Added a local JSON copy of the final test evaluation metrics.
- Added the dataset preparation and Slurm batch scripts to the repository.
- Added Python cache exclusions and verified JSON parsing and Git whitespace checks.
- Committed all changes as 70ffbe3 with message "document CARD DNABERT2 fine-tuning".
=====

[2026-11-05 16:58:12]
Continued the cluster run, repaired two environment and model-runtime failures, and resubmitted fine-tuning.

- Diagnosed the first staging failure as binary FASTA input passed to Biopython and fixed it with a text wrapper.
- Diagnosed the second staging failure as a regular-expression escape error and corrected CARD ARO identifier parsing.
- Confirmed the prepared dataset contains 4,401/943/944 CARD positives with equally sized control sets for train/dev/test.
- Fixed NumPy and scikit-learn incompatibility by pinning NumPy 1.24.4 in the cluster staging script.
- Disabled only DNABERT-2's optional Triton attention path because the cluster Python lacks Python.h; job 32221728 is pending on an A5000 resource.
=====
[2026-11-05 16:43:11]
Set up a CARD-based DNABERT-2 fine-tuning workflow and submitted it to the Bouchet cluster.

- Created local and cluster virtual environments, with package installation moved to an allocated CPU staging job to stay within login-node limits.
- Downloaded the current CARD data archive and verified it includes the nucleotide reference FASTA files required for training.
- Built a reproducible binary dataset pipeline using CARD resistance genes and coding-sequence controls from four bacterial reference genomes.
- Split positives by stable CARD ARO identifier so alleles from the same term cannot appear in more than one data split.
- Compared Slurm start estimates for H100, H200, L40S, and RTX 6000 GPUs, then submitted staging job 32220540 and dependent L40S fine-tuning job 32220541.
=====


