# History.md

=====

[2026-11-28 04:45:00]
Milestone M3: built the robustness evaluation harness and measured baseline fragility on the frozen CARD split.

- Added `scripts/eval_robustness.py` (SFR, size-matched control flip rate, missense flip rate, DFR, embedding shift rate, macro-F1 with ARO-clustered bootstrap CIs), `scripts/eval_card_robustness.sbatch`, and `scripts/test_eval_metrics.py` (18 unit tests for the metric math, no model needed).
- Found and fixed a real dtype bug: loading DNABERT-2 as fp16 breaks its custom attention RoPE path, which builds fp32 tensors ("expected scalar type Half but found Float"). The harness now uses fp32 weights under AMP autocast, which is also what `--fp16` training actually does.
- Found that DFR as the proposal defines it is confounded: a frameshift deletes 1 nucleotide and a nonsense edit changes 3, while a synonymous recoding at p=0.3 changes 98. Comparing them measures edit magnitude, not biological consequence. Added `missense_recode` to `variants.py` as a size-matched destructive control that touches the same codon positions as `synonymous_recode` under the same seed, plus unit tests for it.
- Result: the baseline does not use the genetic code. At matched codon positions and edit size the missense/synonymous embedding shift ratio is 0.979, i.e. the pooled representation is no further from the anchor when the protein is destroyed than when it is preserved. The decision boundary does carry a weak signal: MFR - SFR = +4.9 points at p=0.3 with barely overlapping CIs, and it is concentrated entirely on CARD positives (+9.4 points) and absent from controls (+0.5).
- This is a different failure than the proposal predicted. Baseline SFR is only 7.6% at p=0.3 and 0.6% at p=0.05, so the proposal's success criterion ("SFR drops by at least 10 points") is arithmetically unreachable and would reward a model that ignores its input. Recommended restating it as widening MFR - SFR and pushing the missense/synonymous embedding shift ratio above 1, with macro-F1 within 2 points as the collapse guard.
- Noted that `random_substitute` is not a clean destructive control: it changes one nucleotide per site, so a large share of its edits are themselves synonymous. It came out below SFR (5.65% vs 7.58%) for that reason. Conclusions rest on `missense_recode` instead.
- Re-baselined M2 on the frozen split (job 34913152): accuracy 0.9666, macro-F1 0.9666, Matthews 0.9336, test loss 0.1351 in 5m09s on one H100. This is now the canonical baseline; the pre-freeze numbers are not comparable to anything.
- Had to cancel and resubmit the queued retrain: Slurm had pinned it to a drained node with a 2-hour projected start while a fresh submission started immediately.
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



## Embedding-pooling bug: `hidden_states[-1]` (found during M6 prep)

While cross-checking the M6 miner's shift magnitudes against M3's reported
embedding shift, the two disagreed by 18x on the same model and data. Traced to:

```python
hidden = out.hidden_states[-1]   # intended: last LAYER
```

DNABERT-2's custom modelling code returns `hidden_states` as a **single
`(B, L, H)` tensor**, not the tuple of per-layer states HF's own BERT returns.
`[-1]` therefore indexed the last **sequence in the batch**, not the last layer —
and silently, because the result is still a well-shaped float tensor. The
subsequent masked-mean then broadcast `(L, H)` against a `(B, L, 1)` mask, so every
"pooled embedding" was a function of one arbitrary batch member.

Measured before the fix, one sequence embedded 3.90 apart depending only on its
padding partner, on embeddings of norm 4.40 — most of the vector. After the fix the
same comparison is 1.9e-06.

Scope, established by grep rather than assumed:

| affected | consequence |
|---|---|
| `eval_robustness.py` embedding shift / ESR | **invalid**, recomputed |
| `eval_robustness.py` flip rates, macro-F1 | **valid** — logits verified padding-invariant (2.6204822 vs 2.6204827) |
| `train_contrastive.py` InfoNCE term | **invalid** — the loss was a function of batch composition; sweep killed and resubmitted |
| `flip_distance.py` | **unaffected** — uses logits/margin only, M4 results stand |

Fixed with an explicit `last_layer()` helper that handles both layouts, plus four
regression tests in `test_eval_metrics.py` that assert padding invariance of the
pool and assert that `hidden_states[-1]` on the bare tensor *is* the bug.

The lesson worth keeping: the failure produced plausible numbers of the right
shape at every stage. Nothing raised. The only reason it surfaced is that two
independent scripts computed the same quantity and were compared.

## M5 / M6 / M7 complete

Three arms evaluated on the frozen test split with identical variant seeds, so the
comparison is paired (`scripts/compare_arms.py`):

| metric (p=0.3) | baseline | +contrastive | +hard positives |
|---|---|---|---|
| macro-F1 | 0.9666 | 0.9698 | 0.9603 |
| SFR | 0.0758 | 0.0383 | 0.0347 |
| paired Δ SFR | — | −0.0375 [−0.0525,−0.0156] | −0.0411 [−0.0566,−0.0192] |
| MFR | 0.1247 | 0.1210 (ns) | 0.1215 (ns) |
| ESR missense/syn | 1.340 | 2.680 | 2.670 |
| flipped within 12 edits | 0.2050 | 0.1836 (ns) | 0.1728 (Δ −0.032 [−0.087,−0.003]) |

Things that did not go as planned, and are reported as such:

- **MFR − SFR widening is not statistically established.** Point estimate 0.049 → 0.083,
  but the paired CI on that derived quantity is [−0.0173, +0.0688]. It was going to be
  the headline.
- **The gain is scale-local.** No benefit at p=0.05 or p=0.1; the hard arm is
  significantly *worse* at p=0.05 (+0.0044 [0.0013, 0.0069]).
- **Mining is not "better".** It is the only arm that significantly improves the
  worst-case flip fraction, but it costs 0.95 macro-F1 points and its margin over
  random positives is inside the noise.
- **`frac_hard_beats_random` is a self-fulfilling statistic.** With K=32 candidates the
  null expectation for "best of 32 beats candidate 0" is 31/32 = 0.96875; observed
  0.96943. Only the shift *magnitude* (2.0x) is informative.
- **M7 refined M3.** NT v2's DFR is 0.0375 against DNABERT-2's 0.0023, so DFR is not
  the noise M3 implied -- informative across models, misleading within one.

Contamination controls held: the λ/p sweep ran entirely with `--no_test_eval` and
selected on dev loss; the miner refuses `--split test`; each arm has its own output
directory and result filenames; every GPU job starts with a checksum verify.

## Fourth correction: `missense_recode` was nonsense-containing and 2.08x oversized

Found 2026-11-28 by the project owner, before any of it reached a paper. Full account:
`INVALIDATION_missense_recode.md`.

`SYNONYMS` is keyed by amino acid and includes `'*'`. Building the missense candidate
pool as "every codon of every other group" therefore put all three stop codons in it,
3 of 60 alternatives. At the ~86 codons edited per gene at p=0.3 that is ~4.3 premature
stops per copy, and only 4.9% of outputs were actually missense. Separately, a swap to a
different amino acid costs ~2.4 nucleotides against a synonym's ~1.1, so matching the
number of *codons* edited left the control changing 203.0 nt against the positive's
97.5 — ratio 2.08.

### The decisive control cost one eval job and no retraining

The measured synonymous-only dose response extrapolated to 203 nt predicted SFR ≈ 0.24
against an observed MFR of 0.125, which suggested the published finding had the wrong
sign rather than merely a weak one. Rather than retrain to find out, I evaluated purely
synonymous recodings at larger p, which needs no code change at all:

| p | 0.3 | 0.5 | 0.6 | 0.7 |
|---|---|---|---|---|
| nt changed | 97.5 | 162.5 | **195.1** | 227.5 |
| SFR | 0.0758 | 0.2301 | **0.2907** | 0.3340 |

At 195 nt — the size the contaminated missense actually used — silent edits flip 29.1%,
more than double the 12.5% MFR that was being read as protein-awareness. The
extrapolation had been *conservative*; the true response accelerates faster than
log-linear between p=0.3 and p=0.5.

### Corrected results, both backbones, paired ARO-clustered CIs

| | DNABERT-2 | NT v2 |
|---|---|---|
| MFR − SFR, retracted | +0.0490 | +0.0428 |
| MFR − SFR, corrected | −0.0161 [−0.0454, +0.0276] | +0.0060 [−0.0113, +0.0356] |
| ESR missense/syn, retracted | 1.340 | 1.249 |
| ESR missense/syn, corrected | 1.037 | 0.934 |

The finding is a null, not a reversal: both intervals span zero at every p. But the two
models now *disagree in sign* where the contaminated control had them agreeing, which is
what a null looks like across backbones — and two backbones agreeing on a null is
stronger evidence for the null than either alone.

### Why it survived, and what changed structurally

1. `test_eval_metrics.py:106` is headed "missense is a size-matched destructive
   control" and asserted codon-count parity — a surrogate. It never compared nucleotide
   counts and never checked for stops. Every assertion passed while the property named
   in the heading went untested.
2. `eval_robustness.py` populated `edit_sizes[p]` from the synonymous variant only and
   exposed it as `mean_edit_size_nt` per p, so it read as a property of p shared by all
   conditions. The one number that would have exposed the mismatch was computed for the
   one condition that did not need it.

Structural fixes, chosen so the class of error is caught rather than this instance:
per-condition edit sizes; `warn_on_edit_size_mismatch()` refusing to let a >5% mismatch
pass silently, tested against the historical 2.082 ratio *through the real function*
(the first version of that test exercised a reimplementation, which proves nothing);
nucleotide-parity and zero-stop assertions on a realistic-length fixture, since the
12-codon fixture is too short for stop frequency to bite at all; and paired per-row
difference columns, because MFR − SFR — the corrected headline — had no interval at all,
and separate CIs on two rates cannot settle a difference between them.

### What survived untouched

SFR, CFR, DFR, macro-F1, and all of M4: the flip search explores `synonymous_recode`
only, so the 20.5%-within-12 result and the 27x gap over random are unaffected. Same
for the M2/M2.5 baselines and the frozen split. M6 needs no re-mine, since the miner
generates only synonymous positives.

### The pattern

This is the third time in one project that plausible-looking code produced plausible
numbers and only an independent cross-check caught it (dataset nondeterminism, the
`hidden_states[-1]` pooling bug, this). Two of the three survived a test suite. The
common shape: the test confirmed the *label* on a quantity rather than the *claim* about
it. And note the specific irony — M3 was written to criticise the proposal for comparing
a 1-nucleotide frameshift against a 98-nucleotide recoding, and shipped its own control
with a 2x mismatch while doing so.

## M8–M13: seed replicates, ablations, and four more defects

The proposal's remaining analyses, plus the defects that surfaced while building them.
Nothing here retracts a published number; two things change how published numbers should
be *read*, and those are recorded in `readme.md` and the milestone reports.

### What changed how earlier results should be read

**The baseline's SFR is seed-dependent, and 0.0758 was the low end.** Across seeds 42 / 7 /
13 the baseline gives SFR 0.0758 / 0.1135 / 0.1251. Every report quoting 0.0758 is quoting the
least fragile of three models. The qualitative claim is understated, not overstated, but the
number should not be quoted as typical.

**Flip-within-budget does not replicate.** 0/3 seeds, signs disagree. Contrastive training
halves the flip rate of *random* silent variants and leaves the *targeted* greedy search exactly
as effective. The proposal's framing anticipated neither split, and M5 did not report it because
M5 had one seed.

### Four defects found

**DNABERT-2 is a k-mer tokenizer.** 0.2123 tokens/nt, 4096-entry variable-length BPE, same for
base and fine-tuned. `ATGGCTTTTAAG` → `['ATG','GCTTTTAA','G']`. I had assumed per-nucleotide and
written an alignment gate on that assumption; the gate fired, and its own check was wrong too
(it decoded single tokens looking for one-base strings, found none, reported 0.000 tokens/nt,
and blocked a measurement that needed no gating at all). Before correcting anything I checked
whether any *published* claim depended on the assumption — none did, and M2/M3 already described
the 6-mer truncation qualitatively. What the finding does establish is that the proposal's
integrated-gradients request cannot answer its question: 95.5% of attributed nucleotides sit in a
token crossing a codon boundary.

**DNABERT-2 accepts `inputs_embeds` and then drops it.** `BERTModel.forward` validates the
kwarg, then calls `self.embeddings(input_ids, token_type_ids, position_ids)` without it. The
embedding module sees `input_ids=None` and raises *"Must specify either input_ids or
input_embeds!"* — which also misnames the parameter, so the error points away from the defect.
Two failed jobs to find. Worked around with a forward hook that swaps the embedding module's
output while the model runs its completely normal path, patching no model code.

**A `weight_decay` difference between the two training scripts.** I wrote that no recipe
confound existed after checking learning rate, epochs, batch size, gradient accumulation and
warmup. Wrong: `ContrastiveTrainingArguments` defaults `weight_decay=0.01` and `train.py` leaves
it at the transformers default 0.0. Neither command line mentions it, so **a diff of the two
launch scripts cannot show it** — I checked the visible surface and concluded there was nothing
underneath. Matched arms bound it: real for the CE-only reference's absolute fragility, no effect
on the intervention. The symptom had already appeared as a λ=0 arm that was *more* fragile than
the baseline it was meant to reproduce.

**`aggregate_seeds.py` inflated its own confidence intervals.** Built its row→group map with
`{int(i): g for i, g in enumerate(doc["per_row_groups"])}`. `enumerate` over a dict yields its
**keys**, so `g` was the row-index string, every row became its own cluster, and the
ARO-clustered bootstrap degraded to the row-wise one this project explicitly rejects: 1863
clusters instead of 925, CI [+0.061, +0.083] against the published [+0.041, +0.110]. **The point
estimate was identical to the published +0.0718**, so the standard defence — does it reproduce
the number you already trust — passed cleanly while the interval, which is the entire content of
the claim, was 2.8x too narrow. Caught only by comparing `n_clusters` against the artifact that
published the number. I then made the *same* `enumerate` mistake again in a throwaway analysis
script the same day, which is the argument for pinning it in the test suite rather than in
attention.

### Smaller ones, all caught before results were reported

- `is_transition` returned `(a in PURINES) != (b in PURINES)` — a transversion predicate.
  `A>G` returned `False`. Caught by a three-case sanity print in a throwaway script.
- A test written as `all(... for _ in [0])`: iterates once over a constant, passes whatever the
  code does. The fourth instance of this shape in the project.
- `--multi-per-cell` was accepted and silently ignored, so the intended replication never
  happened and the first multi-edit probe ran at 288 variants per cell with intervals as wide as
  its effects.
- A paired-comparison loop looked cells up by display name in a tuple-keyed dict, did nothing,
  and still wrote an empty `_paired` key that looked like a completed analysis.
- `genes` holds `(row, seq)` tuples; `zip(genes, pos)` unpacked as `(s, pv)` bound `s` to the
  whole tuple, which reached the tokenizer as a non-string.
- `load_rows` returns three values, not two, and `embedding_maps.py` assumed two. Caught by
  checking the signature instead of remembering it.
- `n_genes` in the probe output counted variants, not genes.

### The pattern, restated because it kept paying

Seven corrections, and the same shape every time: **a check that confirms the label on a
quantity rather than the claim about it.** "The control is size-matched" checked a name instead
of a nucleotide count. "Last layer" checked a phrase instead of a return type. "Missense
control" checked a function name instead of a stop-codon count. The aggregator reproduced a
known point estimate while its interval was wrong by 2.8x. A test that passes for the wrong
reason is worse than no test, because it retires the suspicion.

The defensive habits that actually caught things, in order of yield: comparing an independently
computed value of the same quantity (18x apart, and 2.8x apart); asserting on a structural
property rather than a value (exact nucleotide parity, zero stop codons, cluster count against a
published artifact); and running a small sanity case whose answer I could compute by hand
(`is_transition`, the k-mer mapping, the impossible `pos2_syn` cell).

---

## Documentation consolidation: `milestones.md` and a numbers audit

Task: add a root `milestones.md` stating each milestone's question and answer, and move the
per-milestone reports into `milestone reports/`.

**A name collision had to be resolved, not ignored.** The repository already had `MILESTONES.md`.
On a case-insensitive checkout (macOS, Windows) `milestones.md` and `MILESTONES.md` are the same
file, so keeping both would have silently broken one of them for anyone who cloned on a laptop.
`MILESTONES.md` was merged into `milestones.md` -- its three-arms table, the M4/M5 -> M6 dependency
correction, and the full contamination-control list -- and removed. All references in `readme.md`,
`REPRODUCE.md` and `INVALIDATION_missense_recode.md` were repointed.

**Writing the index turned into an audit, because the point of the document was that its numbers
were true.** Every figure was re-extracted from the result JSONs rather than copied from the
reports, which surfaced five places where prose had drifted from the artifacts:

1. **`tokens/nt` was 0.2123 in two documents and matches no artifact.** The artifacts record 0.2078
   (40-gene IG sample) and 0.2153 (500-gene probe); measured over all 1,888 test rows it is
   **0.2153** (0.2154 over valid CDS), mean token **4.64 nt**. The 0.2123 looks like a mean of two
   samples that was never recomputed from either.
2. **Test counts were wrong in two documents.** `milestones.md` said 38, `REPRODUCE.md` said 22; the
   suite prints **74** checks. Both were written from memory at different times and neither was
   counted.
3. **`pos2_syn` was described as "0%" and "does not exist", which is nearly right and slightly
   false.** Recomputing over the full split gave 0.14% position-2 synonymous options, contradicting
   a claim stated as an absolute. Enumerating the genetic code found the reason: the only codon pair
   differing solely at position 2 that preserves its encoding is **TAA <-> TGA, both stop**. Within
   sense codons it genuinely does not exist; the 0.14% is terminal and internal stop codons. The
   claim is now stated exactly, and it is stronger than the vague version.
4. **The M10 feasibility denominator was 1,900; the artifacts say 1,861/1,863.** While fixing it,
   the "~28 vs ~600 options per gene" became measured: **29.4 vs 615.4**, a 21x scarcity, and 11
   genes cannot supply 40 position-3 edits against 1,477 that cannot supply 40 position-1 ones.
5. **M2's truncation note assumed a fixed 6-mer tokenizer** ("861 nt is ~144 tokens"). DNABERT-2 is
   variable-length BPE, so the median gene is ~185 tokens. Tokenizing all 1,888 rows quantified the
   truncation that three reports described only qualitatively: **6 valid-CDS genes exceed 512 tokens**
   (517-552) and are clipped.

**One scare that was not a bug.** Baseline and contrastive flip-distance both report median 8.0 and
mean 7.723, which looks like a copied array. The histograms are genuinely different (382 vs 354
flips, different shapes); the means are 7.7225 and 7.7232 and coincide at three decimals. Checked
before believing it either way.

**And one apparent contradiction between reports that was a sampling artifact.** M7 recorded "0/400
sampled rows truncated" while M2/M3 describe truncation as real. Both are true: the 6 long genes are
1,888 rows deep in a 400-row sample (~28% chance of missing all six), and M7's line was about NT v2's
tokenizer anyway. M7 now carries a scope note saying the claim must not be generalised across
tokenizers.

The shape is the same as the seven code corrections, one level up: **numbers transcribed between
documents drift, and only re-deriving them from the artifact that produced them detects the drift.**
Every one of the five above was plausible enough to survive reading. None would have been caught by
re-reading the prose.

=====
[2026-12-10 23:34:52]
Prepared a concise project report covering the research question, related work, methods, experiments, findings, and limitations.
- Used the frozen CARD dataset manifest for split sizes, class balance, and sequence lengths.
- Reported corrected missense-control results and explained the earlier invalidation.
- Compared classification-only and contrastively trained DNABERT-2, with Nucleotide Transformer as a second backbone.
- Included numerical results, uncertainty intervals, targeted-search findings, and ablation and recoding-rate analyses.
- Cited six related works and noted the limits of protein-preserving edits and dataset generalization.
=====

=====
[2026-12-10 23:35:19]
Prepared the project report and its history entries for a Git commit and push.
- Confirmed the current branch is main.
- Confirmed origin points to the genome-robustness repository.
- Included the requested project report in the commit.
- Included the required history entries with the report.
- Checked the worktree before staging the changes.
=====
