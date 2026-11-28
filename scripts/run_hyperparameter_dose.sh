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
# 3. lambda=0.0 is the objective-isolation anchor, and it exposed a confound I had
#    written off. I first checked the two launch scripts, saw learning rate 3e-5, 5
#    epochs, per-device batch 8, gradient accumulation 4 and warmup 50 identical, and
#    concluded the recipe confound was absent. That was wrong, and wrong in the way that
#    is easiest to miss: ContrastiveTrainingArguments sets weight_decay=0.01 as a DATACLASS
#    DEFAULT while train.py leaves it at the transformers default of 0.0. Neither command
#    line mentions it, so a diff of the two launch scripts cannot show it.
#
#    The lambda=0 arm came out SFR 0.1110 against M2's 0.0758 -- a CE-only fine-tune that
#    is markedly MORE fragile than the baseline it was supposed to reproduce. Weight decay
#    is the one known difference between them, so it cannot currently be excluded as the
#    cause. Two follow-up arms with WEIGHT_DECAY=0.0 bound the question: lambda=0 either
#    reproduces M2's SFR (recipe equivalent, the fragility was weight decay) or it does not
#    (train_contrastive.py differs from train.py in some further way), and lambda=1 either
#    keeps its MFR - SFR gain (the headline is not a weight-decay artifact) or loses it.
#
#    What the existing lambda ladder still establishes on its own: all four lambda arms
#    share weight_decay 0.01, so the trend across lambda is a dose-response of the
#    objective at fixed regularisation, and the lambda=0 point is the correct internal
#    reference for "the InfoNCE term did this". What it does NOT license is comparing any
#    of them to M2 as though only the objective differed.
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
