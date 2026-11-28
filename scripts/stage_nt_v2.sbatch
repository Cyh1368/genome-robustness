#!/bin/bash
# Milestone 7, stage 1: fetch Nucleotide Transformer v2 and record the tokenizer
# facts the rest of M7 depends on.
#
#   sbatch --wait scripts/stage_nt_v2.sbatch
#
# v2 rather than v1: v1 is gated (401 without an approved HF account). v2 is
# ungated. The two also differ in a way that changes every length setting below:
# v1 used a 6-mer BPE tokenizer, v2 uses an EsmTokenizer with one token per
# nucleotide. Carrying DNABERT-2's model_max_length 512 across would silently
# truncate ~60% of CARD genes to 512 nucleotides.
#SBATCH --job-name=stage-nt
#SBATCH --partition=day
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/nfs/roberts/project/cpsc4710/cpsc4710_ch2499/genome-robustness/logs/stage-nt-%j.out
#SBATCH --error=/nfs/roberts/project/cpsc4710/cpsc4710_ch2499/genome-robustness/logs/stage-nt-%j.err

set -euo pipefail
ROOT=/nfs/roberts/project/cpsc4710/cpsc4710_ch2499/genome-robustness
cd "$ROOT"
source .venv/bin/activate
export HF_HOME="$ROOT/.cache/huggingface"
export TRANSFORMERS_CACHE="$HF_HOME"
mkdir -p logs

python - <<'PY'
import csv, statistics
from pathlib import Path
from transformers import AutoTokenizer

ID = "InstaDeepAI/nucleotide-transformer-v2-100m-multi-species"
tok = AutoTokenizer.from_pretrained(ID, trust_remote_code=True)
print(f"tokenizer class : {type(tok).__name__}")
print(f"model_max_length: {tok.model_max_length}")
print(f"pad token       : {tok.pad_token!r} ({tok.pad_token_id})")
print(f"eos token       : {tok.eos_token!r} ({tok.eos_token_id})")
print(f"vocab size      : {len(tok)}")

# The number that decides model_max_length for M7: how many CARD/CDS nucleotides
# survive at each candidate cap.
rows = list(csv.reader(open("data/frozen/card_amr_binary_v1/test.csv")))[1:]
lens = [len(r[0]) for r in rows]
print(f"\ntest split nt lengths: median {statistics.median(lens):.0f}, "
      f"max {max(lens)}, mean {statistics.mean(lens):.0f}")
for cap in (512, 1024, 2048, 4096):
    ids = tok([r[0] for r in rows[:400]], add_special_tokens=True)["input_ids"]
    trunc = sum(1 for L in (len(x) for x in ids) if L > cap)
    print(f"  cap {cap:5d}: {trunc:3d}/400 sampled rows truncated "
          f"({trunc/400:.1%});  max tokens observed {max(len(x) for x in ids)}")

# One token per nucleotide, or not? Check the ratio explicitly rather than trusting
# the model card.
one = tok(rows[0][0], add_special_tokens=True)["input_ids"]
print(f"\nrow 0: {len(rows[0][0])} nt -> {len(one)} tokens "
      f"(ratio {len(one)/len(rows[0][0]):.3f})")
Path("results/NT_V2_TOKENIZER_FACTS.txt").write_text(
    f"id: {ID}\ntokenizer: {type(tok).__name__}\n"
    f"model_max_length: {tok.model_max_length}\nvocab: {len(tok)}\n"
    f"nt->token ratio: {len(one)/len(rows[0][0]):.4f}\n"
    f"test median nt: {statistics.median(lens):.0f}, max nt: {max(lens)}\n")
print("\nwrote results/NT_V2_TOKENIZER_FACTS.txt")
PY

echo "Staging complete ($(date -Is))"
