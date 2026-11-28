#!/bin/bash
# Seed replicates for the proposal's "three seeds" requirement.
#
#   sh scripts/run_seed_replicates.sh 7 13
#
# Everything published so far is a single training seed (42, train.py's default, which
# the launch scripts used by omission until SEED/NAME_SUFFIX were added). The corrected
# intervals are wide enough that this matters: baseline MFR - SFR spans -0.045 to +0.028,
# so "not detected" is not yet "absent".
#
# What varies and what does not:
#   - --seed changes model init and epoch shuffling order.
#   - The *variant* seed stays 0. eval_robustness derives every variant from
#     (seed, row, p, j) and not from the model, so replicates stay PAIRED with each
#     other and with seed 42 on identical recodings of identical genes. That is what
#     makes the cross-seed comparison in scripts/compare_arms.py meaningful rather than
#     a comparison of two different variant sets.
#   - The mined hard positives are reused unchanged. They were mined from the seed-42
#     baseline at variant seed 0; re-mining per training seed would make the arms differ
#     in more than the training seed.
set -eu
REPO=/nfs/roberts/project/cpsc4710/cpsc4710_ch2499/genome-robustness
cd "$REPO"
mkdir -p outputs logs results

LAM=1.0; PCON=0.5; TAU=0.1
VSHA=$(sha256sum scripts/variants.py | cut -d' ' -f1)
BASE_CON="contrastive_lam${LAM}_p${PCON}_tau${TAU}"
: > outputs/seed_replicates.ids

for SEED in "$@"; do
  SFX="_s${SEED}"
  # The training script appends NAME_SUFFIX before _hard, so mirror that exactly here;
  # a mismatch means the eval job looks for a directory that was never written, which
  # is what failed jobs 34956651/52.
  M_BASE="$REPO/outputs/card_amr_binary_dnabert2${SFX}"
  M_CON="$REPO/outputs/${BASE_CON}${SFX}"
  M_HARD="$REPO/outputs/${BASE_CON}${SFX}_hard"

  # --- trainings ---
  TB=$(sbatch --parsable --export=ALL,SEED="$SEED",NAME_SUFFIX="$SFX" \
        scripts/run_card_dnabert2.sbatch)
  TC=$(sbatch --parsable --export=ALL,SEED="$SEED",NAME_SUFFIX="$SFX",\
LAMBDA_CON="$LAM",RECODING_P="$PCON",TEMPERATURE="$TAU" \
        scripts/run_card_contrastive.sbatch)
  TH=$(sbatch --parsable --export=ALL,SEED="$SEED",NAME_SUFFIX="$SFX",\
LAMBDA_CON="$LAM",RECODING_P="$PCON",TEMPERATURE="$TAU",\
HARD_POSITIVES="$REPO/data/mined/train_hard_p${PCON}.tsv" \
        scripts/run_card_contrastive.sbatch)

  # --- evaluations: robustness (5 metrics + paired CIs) and flip distance ---
  for pair in "baseline:$TB:$M_BASE" "contrastive:$TC:$M_CON" "hard:$TH:$M_HARD"; do
    NAME=${pair%%:*}; rest=${pair#*:}; DEP=${rest%%:*}; MODEL=${rest#*:}
    ROB=$(sbatch --parsable --dependency=afterok:"$DEP" \
          --export=ALL,MODEL_PATH="$MODEL",TAG="${NAME}${SFX}_test",\
EXPECT_VARIANTS_SHA="$VSHA" scripts/eval_card_robustness.sbatch)
    FLIP=$(sbatch --parsable --dependency=afterok:"$DEP" \
          --export=ALL,MODEL_PATH="$MODEL",TAG="${NAME}${SFX}",\
EXPECT_VARIANTS_SHA="$VSHA" scripts/run_card_flip_distance.sbatch)
    printf 'seed%s %-12s train %-9s robustness %-9s flip %s\n' \
           "$SEED" "$NAME" "$DEP" "$ROB" "$FLIP" | tee -a outputs/seed_replicates.ids
  done
done
echo "variants.py pinned to $VSHA for every eval above"
