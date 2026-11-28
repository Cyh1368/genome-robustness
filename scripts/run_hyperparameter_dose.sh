#!/bin/bash
# M13 -- dose-response of the intervention in lambda and in training-time p.
#
#   sh scripts/run_hyperparameter_dose.sh
#
# Two gaps in what is published, and one confound this closes:
#
# 1. The proposal asks to "vary the contrastive weight lambda and the variant edit rate
#    p". scripts/sweep_card_contrastive.sbatch did sweep both, but on DEV only and with
#    --no_test_eval, which was correct for model selection and wrong for this question.
#    On test, exactly one training configuration has an arm: lambda=1.0, p=0.5.
#
# 2. The "gain is scale-local" finding is about the EVALUATION scale, not the training
#    scale. The p=0.05 row in M5_CONTRASTIVE_REPORT.md is the p=0.5-trained arm scored at
#    p=0.05 variants. It is not a model trained at p=0.05. Reading it as one would make
#    the dose-response curve look measured when it is not.
#
# 3. lambda=0.0 is the objective-isolation anchor. I expected it to rescue a recipe
#    confound -- M2 was fine-tuned with DNABERT_2/finetune/train.py and the contrastive
#    arm with scripts/train_contrastive.py -- but checking the two launch scripts shows
#    learning rate 3e-5, 5 epochs, per-device batch 8 and warmup 50 are IDENTICAL, and
#    ContrastiveDataset.__len__ returns the row count, so optimizer steps per epoch match
#    too. The confound is absent, so this arm is not a rescue; it is still the right
#    control, because it holds train_contrastive.py fixed and varies only the objective,
#    which is what "the InfoNCE term caused the change" actually needs. It also anchors
#    the low end of the curve: without a lambda=0 point, "SFR falls as lambda rises" has
#    no measured zero.
#
#    What does differ at lambda>0 is that each step encodes three sequences instead of one
#    and receives a different gradient. That is the intervention, not a confound.
#
# Every arm uses seed 42, the seed every published number comes from, and variant seed 0,
# so all arms stay paired with the existing baseline on identical recodings.
set -eu
REPO=/nfs/roberts/project/cpsc4710/cpsc4710_ch2499/genome-robustness
cd "$REPO"
mkdir -p outputs logs results

TAU=0.1
VSHA=$(sha256sum scripts/variants.py | cut -d' ' -f1)
: > outputs/hyperparameter_dose.ids

submit() {                       # $1=LAM $2=P
  local LAM=$1 P=$2
  local NAME="contrastive_lam${LAM}_p${P}_tau${TAU}"
  local DIR="$REPO/outputs/$NAME"
  if [ -s "$DIR/config.json" ]; then
    echo "SKIP $NAME -- model already exists (not overwriting a published arm)"
    return
  fi
  local T
  T=$(sbatch --parsable --export=ALL,LAMBDA_CON="$LAM",RECODING_P="$P",TEMPERATURE="$TAU",SEED=42 \
      scripts/run_card_contrastive.sbatch)
  local R
  R=$(sbatch --parsable --dependency=afterok:"$T" \
      --export=ALL,MODEL_PATH="$DIR",TAG="dose_lam${LAM}_p${P}_test",\
EXPECT_VARIANTS_SHA="$VSHA" scripts/eval_card_robustness.sbatch)
  printf 'lam=%-4s p=%-4s train %-9s robustness %-9s %s\n' "$LAM" "$P" "$T" "$R" "$NAME" \
    | tee -a outputs/hyperparameter_dose.ids
}

# lambda sweep at the published edit rate. 0.0 is the recipe-vs-objective control.
for LAM in 0.0 0.5 2.0; do submit "$LAM" 0.5; done
# training-time edit-rate sweep at the published lambda.
for P in 0.2 0.7; do submit 1.0 "$P"; done

echo "variants.py pinned to $VSHA for every eval above"
echo "submit these next, once trainings finish:"
echo "  python scripts/report_robustness.py <the robustness_*.json files listed above>"
