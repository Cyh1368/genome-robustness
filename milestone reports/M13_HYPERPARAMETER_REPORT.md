# M13 — Dose-response of λ and of the training-time edit rate p

## The gap this fills

The proposal asks to "vary the contrastive weight λ and the variant edit rate p".
`scripts/sweep_card_contrastive.sbatch` did sweep both — λ ∈ {0.0, 0.5, 1.0, 2.0} at p=0.3,
and p ∈ {0.1, 0.5} at λ=1.0 — but **on dev, with `--no_test_eval`**. That was the right
choice for model selection and it answers a different question from this one. On test, until
now, exactly one training configuration had an arm: λ=1.0, p=0.5.

A misreading worth closing off first. The "p=0.05" row in `M5_CONTRASTIVE_REPORT.md` is the
**p=0.5-trained arm scored against p=0.05 variants**. It is not a model trained at p=0.05.
The scale-locality finding is about the *evaluation* scale. Nothing in M5 measured the
*training* scale below p=0.5, and reading that row as a training configuration would make the
dose-response curve look measured when it was not.

## Results — all arms vs the seed-42 baseline

All arms: seed 42, variant seed 0, τ=0.1, 5 epochs, LR 3e-5, batch 8, grad-accum 4. Paired
ARO-clustered bootstrap, 2000 resamples, 925 clusters.

| arm | SFR p=0.3 | MFR p=0.3 | MFR − SFR | paired Δ MFR−SFR vs baseline | CFR | macro-F1 |
|---|---|---|---|---|---|---|
| baseline | 0.0758 | 0.0597 | −0.0161 | — | 0.0565 | 0.9667 |
| λ=0.0, p=0.5, wd 0.01 | 0.1110 | 0.0524 | −0.0586 | [−0.0694, −0.0178] **worse** | 0.0625 | 0.9629 |
| λ=0.5, p=0.5 | 0.0373 | 0.0713 | +0.0340 | [+0.0171, +0.0848] | 0.0485 | — |
| **λ=1.0, p=0.5** (published) | 0.0363 | 0.0920 | +0.0557 | [+0.0408, +0.1101] | 0.0614 | 0.9651 |
| λ=2.0, p=0.5 | 0.0388 | 0.0852 | +0.0465 | [+0.0196, +0.1094] | 0.0599 | — |
| **λ=1.0, p=0.2** | 0.0349 | 0.1463 | **+0.1114** | [+0.0885, +0.1756] | 0.0718 | — |
| λ=1.0, p=0.7 | 0.0465 | 0.0944 | +0.0479 | [+0.0312, +0.1002] | 0.0729 | — |

### λ behaves as the method claims

λ=0 sits *below* the baseline, λ=0.5/1.0/2.0 all sit clearly above it, and the interval
excludes zero in every case. The contrastive term, not the training script, is what moves
`MFR − SFR`. The curve then flattens or turns over between 1.0 and 2.0 (+0.0557 → +0.0465),
so λ=1.0 is at or near the plateau rather than on a rising edge.

### p=0.2 beats the published p=0.5, significantly

Direct paired comparison against the published arm, which is the only honest way to make this
claim:

| metric | λ=1.0 p=0.5 (published) | λ=1.0 p=0.2 | paired difference |
|---|---|---|---|
| **MFR − SFR** | 0.0557 | **0.1114** | **+0.0557 [+0.0367, +0.0900]** |
| MFR p=0.3 | 0.0920 | 0.1463 | +0.0543 [+0.0375, +0.0849] |
| SFR p=0.3 | 0.0363 | 0.0349 | −0.0014 [−0.0087, +0.0035] no change |
| CFR p=0.3 | 0.0614 | 0.0718 | +0.0104 [+0.0030, +0.0183] worse |

p=0.2 doubles the discrimination while leaving SFR unchanged. The cost is the control flip
rate: CFR rises by 0.010, significantly. So it is not free robustness — it buys
synonymous/missense separation partly by becoming less rigid overall.

**This is a selection failure and it is reported as one.** The M5 sweep chose p=0.5 on dev
loss. Dev loss is dominated by the classification term and is nearly blind to `MFR − SFR`,
which is the quantity the project is about; the sweep never measured the thing the method
exists to improve. The published configuration is therefore not the best configuration found,
and I have not re-labelled p=0.2 as the method post hoc — M5's numbers stand as the record of
what was selected and reported, and this milestone records that a later, better-targeted
measurement beats it.

The obvious follow-up, not run: select on dev `MFR − SFR` rather than dev loss.

## The λ=0 anomaly, and a confound I first denied

The λ=0 arm is a CE-only fine-tune and should have reproduced M2. It did not: SFR 0.1110
against M2's 0.0758, markedly *more* fragile.

My first written conclusion was that no recipe confound existed, having compared the two
launch scripts and found learning rate 3e-5, 5 epochs, per-device batch 8, gradient
accumulation 4 and warmup 50 identical. **That was wrong, and wrong in the specific way that
is hardest to see: `ContrastiveTrainingArguments` sets `weight_decay=0.01` as a dataclass
default while `train.py` leaves it at the transformers default of 0.0. Neither command line
mentions it, so a diff of the two launch scripts cannot show it.** I checked the visible
surface and concluded there was nothing underneath.

Two arms trained with `WEIGHT_DECAY=0.0` bound the question:

| model | SFR | MFR | MFR − SFR | CFR | macro-F1 |
|---|---|---|---|---|---|
| M2 baseline (train.py, wd 0.0) | 0.0758 | 0.0597 | −0.0161 | 0.0565 | 0.9667 |
| λ=0.0, **wd 0.0** | 0.0847 | 0.0596 | −0.0251 | 0.0627 | 0.9662 |
| λ=0.0, wd 0.01 | 0.1110 | 0.0524 | −0.0586 | 0.0625 | 0.9629 |
| λ=1.0, **wd 0.0** | 0.0359 | 0.0861 | **+0.0502** | 0.0578 | **0.9710** |
| λ=1.0, wd 0.01 (published) | 0.0363 | 0.0920 | +0.0557 | 0.0614 | 0.9651 |

1. **The confound was real and it explains the anomaly.** With weight decay matched, the
   CE-only arm nearly reproduces M2: SFR 0.0847 vs 0.0758, macro-F1 0.9662 vs 0.9667,
   MFR − SFR −0.0251 vs −0.0161. The residual SFR gap of 0.009 sits well inside the
   0.0758–0.1251 seed-to-seed range M8 measured, so it is seed noise, not a further recipe
   difference. The λ=0 arm's SFR of 0.1110 was mostly weight decay.
2. **The headline is not a weight-decay artifact.** λ=1.0 at wd 0.0 still gives
   MFR − SFR +0.0502 against a matched CE-only −0.0251, and paired against the published arm
   it differs on no metric. Its macro-F1 of 0.9710 is the best number in the project.

So the confound mattered for the *absolute* fragility of the CE-only reference and not for the
intervention's effect. Both the over-confident "it's absent" and a hypothetical
"it invalidates everything" would have been wrong.

## Reading

- The method works, and the λ ladder attributes the effect to the objective rather than to the
  training script, at matched regularisation.
- The published hyperparameters are defensible but not optimal: p=0.2 is significantly better
  on the project's own primary metric, and the reason it wasn't chosen is that selection used
  a criterion blind to that metric.
- Nothing here changes M5's reported numbers. They describe the configuration that was
  selected and run.

## Reproducing

```sh
sh scripts/run_hyperparameter_dose.sh
# weight-decay-matched controls:
sbatch --export=ALL,LAMBDA_CON=0.0,RECODING_P=0.5,TEMPERATURE=0.1,SEED=42,WEIGHT_DECAY=0.0 \
  scripts/run_card_contrastive.sbatch
python scripts/compare_arms.py \
  --baseline results/robustness_contrastive_fixed_test.json \
  --arm p0.2=results/robustness_dose_lam1.0_p0.2_test.json \
  --out results/dose_vs_published.json
```

## Caveats

- **Single seed.** M8 established that seed spread is large for the baseline (SFR 0.0758 to
  0.1251) though small for the arms' *differences*. The λ and p ordering would benefit from
  replication, particularly p=0.2 vs p=0.5, which is the one claim here that would change what
  someone should run.
- **τ was never varied on test.** Fixed at 0.1 throughout. Given that ESR more than doubled
  under contrastive training, temperature is the most likely remaining place to find
  something.
- p=0.2's CFR increase is significant and points the wrong way; a p between 0.2 and 0.5 might
  take the MFR gain without the CFR cost, and was not measured.
