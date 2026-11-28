#!/bin/bash
# Submit the corrected-model chain for M5 (random) and M6 (hard) and exit.
#
#   sh scripts/run_fixed_arms.sh <sweep_job_id> <lambda> <p_contrastive> <tag_suffix>
#
# Nothing here retrains mining: mine_hard_positives.py generates only synonymous
# positives, which the missense_recode fix does not touch, so data/mined/ from the
# original run is still valid. Re-mining would burn an hour to reproduce a file that
# cannot have changed.
#
# Dependency notes:
#   - training depends on the sweep, because the sweep's dev scores select lambda and
#     p_contrastive. Selection used contaminated negatives before, which is why the
#     sweep is rerun at all rather than reused.
#   - each arm's robustness and flip-distance evals depend on that arm's training.
#   - compare_arms is CPU-only and depends on both arms' robustness JSONs.
#   - the test split is read exactly once per arm, inside the eval steps.
set -eu
REPO=/nfs/roberts/project/cpsc4710/cpsc4710_ch2499/genome-robustness
cd "$REPO"
mkdir -p outputs logs results

SWEEP=$1; LAM=$2; PCON=$3; SFX=$4
VSHA=$(sha256sum scripts/variants.py | cut -d' ' -f1)
TAU=0.1
# Pass "none" once the sweep has already finished: Slurm drops a completed job from the
# dependency table and then refuses afterok:<id> outright with "Batch job submission
# failed: Job dependency problem", which is not an obvious error for "that already
# happened".
if [ "$SWEEP" = "none" ]; then DEPSWEEP=""; else DEPSWEEP="--dependency=afterok:$SWEEP"; fi
# run_card_contrastive.sbatch derives its output directory from the hyperparameters,
# not from any tag the caller supplies, so the eval steps have to name that directory
# the same way. Getting this wrong is what failed jobs 34956651/34956652: they looked
# for outputs/card_amr_binary_contrastive_fixed, which nothing ever wrote.
NAME_RAN="contrastive_lam${LAM}_p${PCON}_tau${TAU}"
NAME_HARD="${NAME_RAN}_hard"
MODEL_RAN="$REPO/outputs/$NAME_RAN"
MODEL_HARD="$REPO/outputs/$NAME_HARD"
echo "pinning variants.py sha256=$VSHA for every eval in this chain"

# The script reads LAMBDA_CON / RECODING_P / HARD_POSITIVES. The first version of this
# chain passed LAM / PCON / HARD, which the script ignores: both jobs silently fell back
# to the selection file's lambda and p, neither used the mined positives, and both wrote
# to the same output directory. Every one of those failures reported exit 0.
TRAIN=$(sbatch --parsable $DEPSWEEP \
    --export=ALL,LAMBDA_CON="$LAM",RECODING_P="$PCON",TEMPERATURE="$TAU",SEED=1,\
EXPECT_VARIANTS_SHA=$VSHA scripts/run_card_contrastive.sbatch)
# hard-positive arm: reuse the existing mined file, change only the negatives
HTRAIN=$(sbatch --parsable $DEPSWEEP \
    --export=ALL,LAMBDA_CON="$LAM",RECODING_P="$PCON",TEMPERATURE="$TAU",SEED=1,\
HARD_POSITIVES="$REPO/data/mined/train_hard_p${PCON}.tsv",\
EXPECT_VARIANTS_SHA=$VSHA scripts/run_card_contrastive.sbatch)
# Fail fast rather than discovering it after 9 GPU-minutes and two failed evals.
[ -f "$REPO/data/mined/train_hard_p${PCON}.tsv" ] || {
  echo "ERROR: no mined file for p=$PCON; the hard arm would silently become a second" >&2
  echo "       random-positive arm. Available:" >&2
  ls "$REPO/data/mined/" >&2; exit 1; }

C_ROB=$(sbatch --parsable --dependency=afterok:"$TRAIN" \
    --export=ALL,MODEL_PATH="$MODEL_RAN",\
TAG="contrastive_${SFX}_test",EXPECT_VARIANTS_SHA=$VSHA \
    scripts/eval_card_robustness.sbatch)
C_FLIP=$(sbatch --parsable --dependency=afterok:"$TRAIN" \
    --export=ALL,MODEL_PATH="$MODEL_RAN",\
TAG="contrastive_${SFX}",EXPECT_VARIANTS_SHA=$VSHA \
    scripts/run_card_flip_distance.sbatch)
H_ROB=$(sbatch --parsable --dependency=afterok:"$HTRAIN" \
    --export=ALL,MODEL_PATH="$MODEL_HARD",\
TAG="hard_${SFX}_test",EXPECT_VARIANTS_SHA=$VSHA \
    scripts/eval_card_robustness.sbatch)
H_FLIP=$(sbatch --parsable --dependency=afterok:"$HTRAIN" \
    --export=ALL,MODEL_PATH="$MODEL_HARD",\
TAG="hard_${SFX}",EXPECT_VARIANTS_SHA=$VSHA \
    scripts/run_card_flip_distance.sbatch)

# BASE_ROB is the *paired* baseline eval: it carries the per-row block the paired
# bootstrap needs plus the corrected per-condition edit sizes.
# BASE_FLIP reuses the existing M4 baseline rather than recomputing it: the flip
# search explores synonymous_recode only, which this fix does not touch, and it runs
# against the unchanged M2 baseline checkpoint. Recomputing it would spend ~7 GPU
# minutes to reproduce a file that cannot differ.
CMP=$(sbatch --parsable --dependency=afterok:"$C_ROB:$H_ROB:$C_FLIP:$H_FLIP" \
    --export=ALL,\
BASE_ROB=results/robustness_baseline_fixed_paired_test.json,\
BASE_FLIP=results/flip_distance_dnabert2_card_test.json,\
ARMS="contrastive=results/robustness_contrastive_${SFX}_test.json hard=results/robustness_hard_${SFX}_test.json",\
ARMS_FLIP="contrastive=results/flip_distance_contrastive_${SFX}.json hard=results/flip_distance_hard_${SFX}.json",\
OUT=results/arm_comparison_fixed.json, \
    scripts/compare_arms.sbatch)

printf 'STEP3b_train_contrastive %s\nSTEP3c_train_hard        %s\nSTEP3d_contrastive_rob     %s\nSTEP3e_contrastive_flip    %s\nSTEP3f_hard_rob              %s\nSTEP3g_hard_flip             %s\nSTEP3h_compare_arms          %s\n' \
  "$TRAIN" "$HTRAIN" "$C_ROB" "$C_FLIP" "$H_ROB" "$H_FLIP" "$CMP" | tee outputs/step3.ids
echo "sweep=$SWEEP lambda=$LAM p_contrastive=$PCON tag_suffix=$SFX"
