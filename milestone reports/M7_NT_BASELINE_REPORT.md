# M7 — Nucleotide Transformer v2 as a second backbone

> **MFR and the missense/synonymous ratios below were re-measured on 2026-11-28.**
> Finding 2 is retracted: the genetic-code signal did not replicate, because the
> contaminated `missense_recode` had manufactured it in both models. SFR, CFR, DFR,
> macro-F1 and finding 3 are unaffected. See `INVALIDATION_missense_recode.md`.

Date: 2026-11-28 · Jobs 34926994 (train + eval, H100 17m11s), 34954231 (corrected eval)
Code: `scripts/stage_nt_v2.sbatch`, `scripts/run_card_nt.sbatch`,
`scripts/eval_card_nt_robustness.sbatch` ·
Results: `results/robustness_ntv2_fixed_test.json` (corrected),
`results/retracted/robustness_ntv2_card_test_RETRACTED.json` (original),
`results/NT_V2_TOKENIZER_FACTS.txt`

## Why this milestone exists

Every finding in M3–M6 so far is about DNABERT-2. "A genome language model is
fragile to synonymous edits" and "DNABERT-2-117M is fragile to synonymous edits" are
different claims, and the proposal specifies two backbones. M7 is the check that the
project has not spent a week characterising one architecture's quirks.

It is also the milestone that caught a wrong assumption about the model itself, and
one that refines an M3 conclusion.

## A corrected assumption, caught by measuring

The plan going in was that NT v2 tokenises one token per nucleotide and therefore
needs `model_max_length 2048`, since DNABERT-2's 512 would truncate ~60% of CARD
genes to 512 nucleotides. `scripts/stage_nt_v2.sbatch` was written to *measure* that
rather than assume it:

```
tokenizer class : EsmTokenizer
vocab size      : 4107
row 0: 813 nt -> 139 tokens (ratio 0.171)
cap 512: 0/400 sampled rows truncated; max tokens observed 419
```

0.171 ≈ 1/5.85, so NT v2's EsmTokenizer here is a **k-mer tokenizer, not a
per-nucleotide one**. The longest test sequence (2496 nt) is ~427 tokens, so
`model_max_length 512` truncates nothing and the planned 2048 would have been
pointless — and expensive, since attention is quadratic in sequence length. The
whole milestone ran at 512 in 17 minutes.

> **Scope note, added after the fact.** The "0/400 sampled rows truncated" line is about **NT v2's
> tokenizer** and a 400-row sample; it does not mean no gene is long enough to truncate. Measured
> over the full split with **DNABERT-2's** tokenizer, 6 of the 1,863 valid-CDS genes exceed 512
> tokens (517–552) and are clipped — see `M2_DNABERT2_BASELINE_REPORT.md`. A 400-row sample drawn
> from 1,888 has roughly a 28% chance of missing all 6, so the two observations are consistent, but
> the sampling was unlucky and the claim should not be generalised across tokenizers.

Worth stating explicitly because it nearly wasn't: the assumption was wrong, it was
load-bearing for the resource plan, and it survived precisely because the script
printed the ratio instead of trusting the model card.

## Method

`InstaDeepAI/nucleotide-transformer-v2-100m-multi-species`, fine-tuned on the frozen
split with `--lambda_con 0.0` — plain cross-entropy, the M2 objective. v2 rather than
v1 because v1 is gated (401 without an approved HF account).

Same learning rate, epochs, batch, warmup and seed as M2. Every artifact is
`nt`-prefixed and the model has its own output directory, so a second backbone cannot
overwrite a DNABERT-2 number. Evaluated with the same `eval_robustness.py` on the
same frozen test split, same variant seeds.

## Results

> **MFR and every missense/synonymous figure below were re-measured on 2026-11-28**
> after `missense_recode` was found to be introducing premature stops at 2.08x the
> synonymous edit size. SFR, CFR, DFR, macro-F1 and the per-label split are unchanged,
> which is itself a check: only the missense-dependent quantities moved. See
> `INVALIDATION_missense_recode.md`.

| metric | DNABERT-2-117M | NT v2-100m |
|---|---|---|
| macro-F1 (unedited) | 0.9666 | 0.9507 |
| MCC | 0.9336 | 0.9015 |

Robustness on the same 1863 valid-CDS test rows:

| rate | p=0.05 | p=0.1 | p=0.3 | 95% CI at p=0.3 |
|---|---|---|---|---|
| SFR — DNABERT-2 | 0.0058 | 0.0132 | 0.0758 | [0.0489, 0.0994] |
| SFR — NT v2 | 0.0149 | 0.0234 | **0.0772** | [0.0382, 0.1191] |
| CFR — DNABERT-2 | 0.0096 | 0.0141 | 0.0565 | [0.0470, 0.0731] |
| CFR — NT v2 | 0.0163 | 0.0245 | **0.0793** | [0.0484, 0.1150] |
| MFR — DNABERT-2 | 0.0068 | 0.0136 | 0.0597 | [0.0489, 0.0809] |
| MFR — NT v2 | 0.0165 | 0.0246 | **0.0832** | [0.0580, 0.1119] |

Mean nucleotides changed at p=0.3 is 97.51 for **all three** conditions in both models
(synonymous, missense, control), which is the property the retracted control did not
have. Note that corrected MFR now tracks CFR closely in both models — NT's 0.0832
against a control of 0.0793, DNABERT-2's 0.0597 against 0.0565 — which is the
signature of a metric that has stopped measuring anything beyond edit size.

Derived quantities at p=0.3:

| quantity | DNABERT-2 | NT v2 | was (retracted) |
|---|---|---|---|
| MFR − SFR | −0.0161 | +0.0060 | ~~+0.0490 / +0.0428~~ |
| SFR − CFR | +0.0193 | **−0.0021** | unchanged |
| DFR frameshift | 0.0020 | **0.0680** | unchanged |
| DFR nonsense | 0.0026 | 0.0070 | unchanged |
| ESR missense/synonymous | 1.037 | 0.934 | ~~1.340 / 1.249~~ |
| ESR destructive/synonymous | 0.083 | 0.609 | unchanged |
| SFR by label (non-resistant / resistant) | 0.1003 / 0.0508 | **0.1169 / 0.0367** | unchanged |

## Findings

**1. The central fragility result replicates, and closely where it is measured
cleanly.** At p=0.3 the two backbones are within 0.14 points of each other on SFR
(0.0758 vs 0.0772) — the metric that never depended on the broken control. Two
independently pretrained 100M-parameter models, different tokenisers, different
corpora, same fragility to synonymous recoding. The M3 headline is a property of this
task and this family of models, not of DNABERT-2.

Corrected, the picture is more nuanced than the retracted version, which claimed the
two agreed "to within a point" on MFR too. They do not: corrected MFR is 0.0597 vs
0.0832 and CFR is 0.0565 vs 0.0793, gaps of ~2.3 points. So the two models agree
closely on sensitivity to *synonymous* edits and disagree on sensitivity to *any*
large edit, with NT more reactive overall. The replicated quantity is SFR; the
roughly-model-specific quantity is the response to edit magnitude.

**2. RETRACTED — the genetic-code signal does not replicate, because it was never
there.** This finding used to read "MFR > SFR in both, by a similar margin, and ESR
missense/synonymous is above 1 in both (1.340, 1.249)", concluding that weak
protein-consequence sensitivity was not architecture-specific. Both margins came from
the contaminated missense control described in `INVALIDATION_missense_recode.md`.

Corrected, with the control now editing the same codon positions at the same per-codon
Hamming distance and introducing zero stop codons:

| | DNABERT-2 | NT v2 |
|---|---|---|
| MFR − SFR, retracted | +0.0490 | +0.0428 |
| MFR − SFR, corrected | **−0.0161** [−0.0454, +0.0276] | **+0.0060** [−0.0113, +0.0356] |
| ESR missense/syn, retracted | 1.340 | 1.249 |
| ESR missense/syn, corrected | **1.037** | **0.934** |
| paired embedding-shift difference | +0.074 [−0.166, +0.515] | −0.239 [−0.426, +0.127] |

Both paired intervals span zero, and the two models now disagree in *sign* (+0.006 vs
−0.016) where the contaminated control had them agreeing. That disagreement is what a
null looks like across two backbones. The replicated finding is the opposite one: **at
matched edit size neither model distinguishes protein-changing from
protein-preserving edits**, and the ESR ratios straddle 1.0 (1.037, 0.934) rather than
sitting above it. Two backbones agreeing on a null is stronger evidence for the null
than either alone — and it is the more useful result, because it says the fragility
being measured is generic sequence-change sensitivity in genome LMs generally, not a
quirk of one tokenizer or attention scheme.

**3. The random-control critique gets *stronger*, not weaker.** For NT,
SFR − CFR = **−0.0021** at p=0.3: random nucleotide substitutions, which carry no
protein guarantee at all, flip the model *more* often than the synonymous set chosen
to preserve the protein. And CFR > SFR at every p for NT. If M3's finding 1 (the
fragility is largely generic edit sensitivity) had been a DNABERT-2 quirk, this is
where it would have dissolved. It did not — in the second model the control dominates
outright.

**4. NT is relatively more fragile at small edits, and the two converge at large
ones.** At p=0.05 NT's SFR is 2.6x DNABERT-2's (0.0149 vs 0.0058); at p=0.1, 1.8x;
at p=0.3 they are equal. So the models differ most in how much a *small* perturbation
moves them, and agree on how much a *large* one does. Any deployment that expects
small sequencing-level variation should prefer DNABERT-2 on this evidence, and the
proposal's single-p evaluation would have missed the difference entirely.

**5. DFR is not the pure artifact M3 called it — this refines an M3 conclusion.**
M3 reported DFR ≈ 0.0023 for DNABERT-2 and argued it was unusable because a
frameshift is a 1-nucleotide edit against a synonymous recoding's ~98, so DFR vs SFR
measures edit size. NT's DFR is **0.0375**, 16x DNABERT-2's, with frameshift alone at
0.0680 — 34x. Two consequences:

- The claim "DFR is an edit-size meter" is **too strong as stated**. If it were purely
  construction, both models would read ~0.002. NT demonstrably reacts to a
  single-nucleotide deletion, so DFR carries real model information.
- What survives, and is what M3 actually needed it for, is the *within-model*
  objection: DFR and SFR cannot be compared to each other inside one model as
  robustness-versus-sensitivity, because the edit sizes differ 30x. That argument is
  untouched — and NT's ESR destructive/synonymous of 0.609 (vs DNABERT-2's 0.083)
  shows how much the number moves with the model rather than with the biology.

So the correct statement is: **DFR is informative across models and misleading within
one.** M3's demotion of DFR in favour of MFR still stands, because MFR is the
size-matched quantity that makes within-model comparison valid, but M3's phrasing
implied DFR was noise, and it is not.

**6. The false-positive asymmetry replicates and is worse.** In both models, recoding
a *non-resistance* gene is far more likely to flip the call than recoding a
resistance gene — DNABERT-2 0.1003 vs 0.0508 (2.0x), NT 0.1169 vs 0.0367 (3.2x). For
a resistance screen, noise-induced false positives is the operationally bad
direction, and it is the dominant one in both backbones.

## Expected vs. found

Expected: a second data point on whether the M3 fragility findings generalise. Found:
the fragility itself generalises closely on SFR (0.0758 vs 0.0772) and on the class
asymmetry, and so does the *absence* of genetic-code sensitivity once the control is
corrected — MFR − SFR is +0.0060 [−0.0113, +0.0356] here against −0.0161
[−0.0454, +0.0276] for DNABERT-2, both null and disagreeing in sign. An earlier version
of this section claimed the findings generalised "closely, on SFR/MFR/MFR−SFR"; the
MFR−SFR half of that was the two models agreeing on an artifact. Three things came out
differently than expected: NT's tokenizer is k-mer rather than per-nucleotide (which
changed the compute plan), NT's DFR is 16x DNABERT-2's (which required walking back part
of M3's framing), and NT responds more strongly than DNABERT-2 to edit magnitude
(CFR 0.0793 vs 0.0565) while matching it on synonymous sensitivity — so SFR is the
replicated quantity and response to raw edit size is roughly model-specific.

## Deviations from the proposal

1. **Trained with `scripts/train_contrastive.py --lambda_con 0.0` rather than the
   vendored DNABERT-2 `train.py`.** One code path for both backbones; the objective,
   optimiser and schedule are identical to M2's. The consequence is that the
   DNABERT-2 vs NT macro-F1 comparison carries a small code-path confound. It does
   not affect the robustness comparison, which is the point of the milestone and uses
   one shared harness for both.
2. **100M multi-species variant.** The proposal does not name a size. 100M is the
   closest match to DNABERT-2-117M, which keeps "same compute budget" honest.
3. **Baseline only — no contrastive arm for NT.** The user scoped the project to the
   binary CARD task first, and M7's job is to test whether the *findings* generalise.
   A contrastive NT arm is the natural next experiment and is not run.
4. **No LoRA**, consistent with M2/M5.

## Reproduce

```bash
sbatch --wait scripts/stage_nt_v2.sbatch     # prints the tokenizer facts
sbatch --wait scripts/run_card_nt.sbatch     # trains, then runs the same harness
```

## Known limitations

- Single seed, single NT variant, no contrastive arm.
- NT's macro-F1 (0.9507) is 1.6 points below DNABERT-2's, so the two are not at
  matched capability; a robustness difference could in principle be a
  capability-difference artefact. Here it cuts the wrong way for that worry — the
  *weaker* model is the more fragile one at small edits — but the confound exists.
- The DFR refinement in finding 5 is one observation on one additional model. It
  establishes "DFR varies by model", not a mechanism.
