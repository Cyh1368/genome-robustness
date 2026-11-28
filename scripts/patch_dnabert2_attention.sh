#!/bin/bash
# Disable DNABERT-2's optional Triton flash-attention path.
#
# Why: DNABERT-2-117M ships custom modeling code (bert_layers.py) that tries to
# JIT-compile a Triton flash-attention helper. Bouchet's container Python has no
# Python.h, so the JIT fails with a missing-header error. DNABERT-2 has a
# supported pure-PyTorch attention fallback, and setting the symbol to None
# selects it. This changes the attention *implementation* only, not the weights,
# the tokenizer, or the task.
#
# Idempotent: safe to run repeatedly. Called by bootstrap_env.sbatch and by
# run_card_dnabert2.sbatch.
set -euo pipefail

HF_HOME="${HF_HOME:-/nfs/roberts/project/cpsc4710/cpsc4710_ch2499/genome-robustness/.cache/huggingface}"
pattern="$HF_HOME/modules/transformers_modules/zhihan1996/DNABERT-2-117M/*/bert_layers.py"

patched=0
skipped=0
# shellcheck disable=SC2086
for layer_file in $pattern; do
  [ -f "$layer_file" ] || continue
  if grep -q '^flash_attn_qkvpacked_func = None' "$layer_file"; then
    skipped=$((skipped + 1))
    continue
  fi
  sed -i '/^logger = logging.getLogger/a flash_attn_qkvpacked_func = None' "$layer_file"
  patched=$((patched + 1))
  echo "patched: $layer_file"
done

if [ "$patched" -eq 0 ] && [ "$skipped" -eq 0 ]; then
  echo "WARNING: no bert_layers.py found under $HF_HOME/modules yet." >&2
  echo "         Run this after the model has been downloaded with trust_remote_code." >&2
  exit 0
fi
echo "DNABERT-2 attention patch: $patched patched, $skipped already patched."
