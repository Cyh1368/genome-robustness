#!/bin/bash
# Milestone 5/6 evaluation driver: submit the remaining DAG with Slurm
# dependencies so it runs unattended, and so the arm comparison is reproducible
# from one command.
#
#   bash scripts/run_arms_dag.sh
#
# Submits everything from scratch, including the M5 train job and the re-mine. Do
# not run it to "catch up" arms that were already submitted by hand -- it has no
# idempotence check and would queue a second copy of each. It exists so the whole
# arm comparison can be re-run in one command from a clean state.
#
# Each arm gets its own output directory and its own result filenames (TAG is
# prefixed with the arm name), so no arm can overwrite another's numbers. This is
# the mechanism behind "M6/M7 results must not contaminate the others": it is a
# naming rule enforced by the driver, not a reminder.
#
# Arms:
#   baseline      M2 DNABERT-2, cross-entropy only          (already evaluated)
#   contrastive   M5, InfoNCE with random synonymous positives
#   hard          M6, InfoNCE with mined hard positives
#
# The hard arm depends on the p=0.5 re-mine, because run_card_contrastive.sbatch
# refuses to train a mined file whose recoding_p differs from the training p -- a
# mined positive and a randomly generated negative at different edit budgets would
# make the contrast meaningless.
set -euo pipefail
ROOT=/nfs/roberts/project/cpsc4710/cpsc4710_ch2499/genome-robustness
cd "$ROOT"

LAM=$(python3 -c "import json;print(json.load(open('results/contrastive_sweep_selection.json'))['lambda_con'])")
P=$(python3 -c "import json;print(json.load(open('results/contrastive_sweep_selection.json'))['recoding_p'])")
TAU=$(python3 -c "import json;print(json.load(open('results/contrastive_sweep_selection.json'))['temperature'])")
echo "dev-selected configuration: lambda=$LAM p=$P tau=$TAU"

# --- M5: train the selected configuration, test split read exactly once here ---
M5=$(sbatch --parsable --export=ALL,LAMBDA_CON=$LAM,RECODING_P=$P,TEMPERATURE=$TAU \
      scripts/run_card_contrastive.sbatch)
echo "M5 train          $M5"

# --- M6: re-mine at the selected p, then train on the mined positives ---
MINE=$(sbatch --parsable --export=ALL,RECODING_P=$P,CANDIDATES=32 \
       scripts/mine_card_hard_positives.sbatch)
echo "M6 mine (p=$P)    $MINE"

M6=$(sbatch --parsable --dependency=afterok:$MINE \
      --export=ALL,LAMBDA_CON=$LAM,RECODING_P=$P,TEMPERATURE=$TAU, \
               HARD_POSITIVES=$ROOT/data/mined/train_hard_p${P}.tsv \
      scripts/run_card_contrastive.sbatch)
echo "M6 train          $M6"

# --- evaluate both arms with the same two harnesses as the baseline ---
for arm in contrastive hard; do
  case "$arm" in
    contrastive) DEP=$M5; NAME="contrastive_lam${LAM}_p${P}_tau${TAU}" ;;
    hard)        DEP=$M6; NAME="contrastive_lam${LAM}_p${P}_tau${TAU}_hard" ;;
  esac
  OUT="$ROOT/outputs/$NAME"
  R=$(sbatch --parsable --dependency=afterok:$DEP \
        --export=ALL,MODEL_PATH=$OUT,TAG="${arm}_card_test" \
        scripts/eval_card_robustness.sbatch)
  F=$(sbatch --parsable --dependency=afterok:$DEP \
        --export=ALL,MODEL_PATH=$OUT,TAG="${arm}_card_test" \
        scripts/run_card_flip_distance.sbatch)
  echo "  $arm: robustness $R, flip-distance $F"
done

echo
echo "DAG submitted. Monitor with:  squeue --me -o '%.9i %.20j %.8T %.10M %.28R'"
