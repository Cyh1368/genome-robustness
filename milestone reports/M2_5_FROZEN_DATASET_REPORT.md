# M2.5 — Determinism fix and frozen canonical split

Date: 2026-11-27 · Commit `0235dd8` · Manifest: `results/dataset_manifest_card_amr_binary_v1.json`

This milestone is not in the proposal. It exists because M2 could not be
reproduced, and it is the milestone that makes every number in M3–M7 mean anything.

## Why it was added

The M2 rebuild produced macro-F1 0.9666 against a committed reference of 0.9565 —
1.0 point, far outside run-to-run noise. The training script, hyperparameters and
seed were identical. The dataset was not.

`scripts/prepare_card_dataset.py` built the negative pool with

```python
list(set(controls))
```

Python's `set` iteration order for `str` depends on string hashing, and CPython
enables `PYTHONHASHSEED=random` by default. So **the split membership changed on
every run**, in every process, with no seed able to pin it. Consequences:

- Any "reproduction" of a published metric was measuring a different test set.
- Two runs of the same job were not comparable, so a robustness delta between two
  models could have been dataset drift.
- Nothing about the pipeline was wrong *statistically* — each draw was a valid
  balanced split — which is exactly why the bug survived a passing test suite. The
  M1 invariant tests all passed on every draw.

Confirmed by `scripts/verify_dataset_determinism.sbatch`: two consecutive builds
under the old code disagreed; under the fix, three builds across two different
`PYTHONHASHSEED` values are byte-identical. Recorded pass:
`results/DATASET_DETERMINISM_PASS.txt`.

## What was built

1. **Fix**: `list(set(controls))` → `sorted(set(controls))`. One line. Determinism
   now comes from sorting, not from the environment, so it holds regardless of
   `PYTHONHASHSEED`.
2. **`--reuse` flag** on the builder, so downstream jobs read one fixed directory
   instead of silently rebuilding.
3. **Freeze + verify** — `scripts/freeze_dataset.py`. Writes a manifest of SHA256
   over every split and every raw input file; `verify` re-checks it and exits
   non-zero on any mismatch.
4. **Checksum gate in the job scripts.** `run_card_dnabert2.sbatch`,
   `eval_card_robustness.sbatch`, `run_card_flip_distance.sbatch`,
   `sweep_card_contrastive.sbatch` and `run_card_contrastive.sbatch` all call
   `freeze_dataset.py verify` as their first substantive step, so a job fails in
   seconds rather than after 20 minutes of GPU time if the data drifted.
5. **Metadata sidecars** — `scripts/build_split_metadata.py` writes
   `{split}.meta.csv` mapping each row to its ARO term or source genome. Sidecar
   rather than extra CSV columns because the DNABERT-2 `train.py` reader treats a
   CSV with more than 2 columns as a sequence-*pair* file and would silently
   misparse. These groups are what M3's ARO-clustered bootstrap resamples.
6. **Quarantine, not deletion.** Pre-freeze artifacts were renamed with a
   `PREFREEZE` marker and the old draw kept at
   `data/card_amr_binary_pre_freeze/`. Nothing was overwritten, so the 0.9565
   reference remains checkable against the data that produced it.

## The canonical split

`data/frozen/card_amr_binary_v1/`, seed 42:

| split | rows | positives | controls | unique | median nt | SHA256 (first 16) |
|---|---|---|---|---|---|---|
| train | 8802 | 4401 | 4401 | 8750 | 861 | `0469b59fe1d5821e` |
| dev | 1886 | 943 | 943 | 1880 | 864 | `06b7d1f91d0ba31f` |
| test | 1888 | 944 | 944 | 1884 | 861 | `818c3103ad46c0ae` |

Test split: 1863 valid CDS (98.7%), 941 distinct ARO groups among positives,
controls drawn from 4 genomes, 0 unmatched rows in the sidecar.

## Expected vs. found

There was no expected result — the expectation was a property, not a number:
**the same command must produce the same bytes.** That now holds and is checked
automatically.

The unfixed finding is the useful one: a 1.0-point published metric difference was
caused entirely by unspecified set ordering. Nothing in the model, the objective,
or the hyperparameters.

## Deviations from the proposal

The proposal assumes a single fixed split shared by all 16 planned runs and never
addresses how that fixity is achieved. It says "across the same data split and
compute budget" as though it were automatic. It is not, on CPython, when the
builder touches a `set`. This milestone adds the mechanism the proposal assumed.

## Reproduce

```bash
python3 scripts/freeze_dataset.py verify \
    --version card_amr_binary_v1 --data-dir data/frozen/card_amr_binary_v1
sbatch --wait scripts/verify_dataset_determinism.sbatch   # regression test
```

## Known limitations

- The freeze pins bytes, not provenance of the *task*. CARD and the reference
  genomes are re-downloadable and could change upstream; the manifest hashes the
  raw inputs so an upstream change is detectable, but nothing re-fetches
  automatically.
- Splitting is by sequence, not by ARO family, so near-identical alleles of the
  same resistance gene can straddle train/test. The per-ARO cap of 20 limits this
  but does not eliminate it. The ARO-grouped bootstrap in M3 correctly reflects the
  uncertainty this creates; it does not remove the leakage. A proper fix is a
  grouped split, which would change the split and so is deliberately deferred
  rather than slipped in mid-project.
