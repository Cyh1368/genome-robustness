# INVALIDATION — `missense_recode` is not size-matched and is mostly nonsense

Raised: 2026-11-28, by the project owner. Confirmed same day.
Status: **fix implemented, all affected experiments being rerun** (see *Rerun status* at the end).
Affected code: `scripts/variants.py::missense_recode`
Affected reports: M1, M3, M5, M6, M7, `readme.md`, `MILESTONES.md`

## What was claimed

`missense_recode` was introduced at M1 as a replacement for the proposal's DFR, and
the whole M3 analysis rests on it. The claim, stated in the function docstring and
repeated in five reports:

> With the same seed, `missense_recode` and `synonymous_recode` pick the same codon
> positions and change the same number of codons; the only difference is whether the
> amino acid changes.

and in `M3_ROBUSTNESS_REPORT.md`:

> `missense_recode` edits exactly the same codon positions under the same seed as
> `synonymous_recode`; the only difference is whether the amino acid changes.

On that basis MFR − SFR was read as genetic-code sensitivity at matched edit size, and
it was the centrepiece of the critique of the proposal's DFR metric.

## What the code did

```python
# scripts/variants.py:179
alternatives = [c for aa, cs in SYNONYMS.items() if aa != current for c in cs]
```

`SYNONYMS` is keyed by amino acid **including `'*'`**, so all three stop codons are in
the pool: 3 of 60 alternatives. Two independent defects follow.

1. **Not missense.** ~5% of edited codons become stops. At the ~86 codons edited per
   gene at p=0.3, that is ~4.3 premature stops per copy. Only **4.9%** of "missense"
   copies are actually pure missense; the rest are nonsense variants.
2. **Not size-matched.** A codon swap to a different amino acid costs ~2.4 nucleotides;
   a synonym costs ~1.1. Measured on the frozen test split with the pipeline's own
   variant seeds:

| quantity | synonymous | "missense" | ratio |
|---|---|---|---|
| nucleotides changed (p=0.3) | 97.5 | **203.0** | **2.08×** |
| copies with ≥1 premature stop | 0 | **95.1%** | — |
| premature stops per copy | 0 | **4.34** | — |
| copies that are pure missense | 100% | **4.9%** | — |

(1863 valid CDS × 5 variants = 9315 pairs. The reporter's independent synthetic-gene
test gave 99% / ~4 stops / 201 vs 101 nt — same phenomenon, agreeing to within the
gene-length distribution.)

So the control differs from the positive in **three** ways, not one: amino-acid
outcome, edit size (2×), and edit *kind* (introduced stop codons).

## Why it was not caught

Two reasons, both worth keeping as lessons rather than fixing silently.

1. **The test asserted a surrogate for its own title.** `scripts/test_eval_metrics.py:106`
   reads `print("\nmissense is a size-matched destructive control")` and then checks
   that missense changes as many **codons** as the synonymous edit, that length is
   preserved, and that the protein changed. It never compares **nucleotide** counts and
   never checks for stop codons. Every assertion passed; the property named in the
   heading was never tested.
2. **The harness reported only one condition's edit size.** `eval_robustness.py:106`
   appends to `edit_sizes[p]` from the *synonymous* variant alone, and the result JSON
   exposes it as `mean_edit_size_nt` per p with no condition dimension — so it read as a
   property of the p value, shared by all conditions. The number that would have exposed
   the 2× mismatch was being computed, for the one condition that did not need it.

## Why this probably reverses a headline finding rather than merely weakening it

The measured synonymous-only dose response on the baseline:

| p | nt changed | SFR |
|---|---|---|
| 0.05 | 16.3 | 0.0058 |
| 0.10 | 32.5 | 0.0132 |
| 0.30 | 97.5 | 0.0758 |

Local log-log slope at the top of the range is 1.59. Extrapolated to the **203 nt that
"missense" actually used**, that predicts SFR ≈ **0.24** — against an observed MFR of
**0.125**. Edit size alone therefore predicts a *higher* flip rate than missense
achieved. "MFR > SFR, therefore the model respects the genetic code" is likely an
artifact of edit magnitude, and the sign may be inverted.

Partial mitigant, recorded because it cuts against the alarm: DFR-nonsense is only
0.0026, so a *single* introduced stop barely moves DNABERT-2 — edit size is probably the
dominant confound here, not stops. That is DNABERT-2-specific; NT v2's DFR is 16×
higher, so the stop confound may matter more there.

## Invalidated

| claim / number | where | status |
|---|---|---|
| MFR − SFR = +0.0490 as genetic-code signal | M3 finding 3 | **invalid** |
| "size-matched destructive control" framing | M1, M3, M5, M6, M7, readme, MILESTONES | **invalid** |
| ESR missense/synonymous 1.340 | M3 | **invalid** |
| ESR missense/synonymous 2.680 ("largest effect in the project") | M5 finding 5 | **invalid** |
| ESR missense/synonymous 1.249, MFR 0.1200 | M7 findings 2, 5 | **invalid** |
| contrastive **training negatives** | M5, M6 | **contaminated** — model was trained to push away sequences containing premature stops, so "learned protein-awareness" may be learned stop detection |
| M5/M6 arm comparison for MFR, ESR, MFR−SFR | M5, M6, `arm_comparison.json` | **invalid** |
| M7 replication of MFR/ESR | M7 | **invalid** (same generator) |

## Survives, untouched

- **SFR, CFR, DFR, macro-F1, MCC** — none use `missense_recode`.
- **All of M4.** `flip_distance.py` searches over `synonymous_recode` only. The 20.5%-within-12 result and the 27× gap over the random control stand.
- **M1's synonymous invariants** — `synonymous_recode` is verified protein-identical by an independent test, and that test checks the right thing.
- **M2, M2.5** entirely.
- M5's measured SFR drop (0.0758 → 0.0383) is a valid measurement *of the model that was trained*, but that model had contaminated negatives, so both the number and its interpretation change after retraining.

## The fix

Measured before implementing, because "match the edit size" is only useful if it is
achievable. Synonymous edits land at per-codon Hamming distance 1 (82.4%), 2 (12.7%)
or 3 (4.9%). For **every** recodable position and **every** distance the synonymous
choice happens to use, a stop-free missense codon at that **same** distance exists
**100%** of the time (177,050 positions over 600 genes). So the corrected generator is
identical in positions *and* identical in nucleotides changed — exact, not approximate.

1. Exclude `'*'` from the amino-acid groups considered.
2. Restrict candidates at each position to the Hamming distance the synonymous choice
   achieved at that same position under the same seed.
3. Report **per-condition** edit size, and have the harness **warn** when two conditions
   it is comparing differ by more than 5% in mean edit size.
4. Tests: zero premature stops; protein length preserved; nucleotide-count parity
   within ±2%; same positions edited as the synonymous control.
5. New permanent metric: **SFR at the same nucleotide budget as MFR**, so this confound
   cannot recur silently.

## Rerun status

| step | what | status |
|---|---|---|
| 0 | Decisive cheap control: baseline SFR at p=0.5/0.6/0.7 | **done, job 34953114 — finding REVERSES** |
| 1 | Fix `missense_recode`; per-condition edit size; edit-size warning; new tests | |
| 2 | Re-evaluate DNABERT-2 and NT v2 baselines with the corrected generator | |
| 3 | Re-run λ/p sweep (selection used contaminated negatives) → retrain M5 → retrain M6 → re-evaluate both arms (robustness + flip distance) → `compare_arms` | |
| 4 | Correct M1, M3, M5, M6, M7, `readme.md`, `MILESTONES.md` | |

No re-mine is needed for M6: `mine_hard_positives.py` generates only synonymous
positives, which are unaffected.

## Step 0 result: the finding does not merely weaken, it inverts

One eval job, five minutes, no retraining. Purely synonymous recodings — protein
identical, no stop codons possible — measured at larger p so that the nucleotide budget
brackets the 203 nt the contaminated missense actually used:

| p | synonymous nt changed | SFR | contaminated MFR at that p |
|---|---|---|---|
| 0.05 | 16.3 | 0.0058 | 0.0102 |
| 0.10 | 32.5 | 0.0132 | 0.0200 |
| 0.30 | 97.5 | 0.0758 | 0.1247 |
| 0.50 | 162.5 | **0.2301** | 0.2919 |
| 0.60 | **195.1** | **0.2907** | 0.3539 |
| 0.70 | 227.5 | 0.3340 | 0.3897 |

At **195 nt** — the size the contaminated missense actually used — **silent edits flip
29.1%**, against the **12.5%** MFR that was reported as evidence of genetic-code
sensitivity. The extrapolation in the section above predicted 0.24 and so was
*conservative*; the true dose response accelerates faster than log-linear between
p=0.3 and p=0.5.

So the published claim had the wrong sign. At matched edit size, changing amino acids
is **less** likely to flip DNABERT-2 than changing nothing about the protein. The
correct statement is not "weak genetic-code structure" but that the model's flip
behaviour is dominated by raw sequence change and is, if anything, *anti*-correlated
with protein consequence. That is a stronger and less comfortable result than the one
being retracted, and it is what the corrected analysis will now measure properly.

Note what made this cheap: the decisive control needed no new code and no retraining,
only three larger p values on an existing checkpoint. The retraining that follows is to
correct the *models*, not to settle this question.

## Results of the rerun

_Filled in below as steps complete._
