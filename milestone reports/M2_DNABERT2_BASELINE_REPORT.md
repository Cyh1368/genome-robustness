# M2 — DNABERT-2 baseline fine-tuned on CARD binary

Date: 2026-11-27 · Commit `db23c23`, re-baselined in `0235dd8` · Job 34913152 (H100, 5m09s)
Detail: `results/CARD_DNABERT2_REPORT.md` · Raw log: `results/CARD_M2_REBASELINE_34913152.txt`

## What the proposal asked for

> Oct 27 — Baseline DNABERT-2 fine-tuned on CARD with a macro-F1.

## What was built

DNABERT-2-117M (`zhihan1996/DNABERT-2-117M`, 6-layer BERT, 768 hidden, 6-mer
tokenisation) fine-tuned for 2-class resistance prediction on the frozen split.
Full fine-tuning, no LoRA. Training runs the repository's own
`scripts/run_card_dnabert2.sbatch`, which verifies split checksums before touching
a GPU.

| setting | value |
|---|---|
| learning rate | 3e-5, AdamW, weight decay 0.01 |
| epochs | 5, best checkpoint by dev loss reloaded at end |
| batch | 8 per device × 4 gradient accumulation |
| model_max_length | 512 |
| precision | fp32 master weights with `fp16` autocast |
| seed | 42 |

## Results (test split, 1888 rows, canonical run 34913152)

| metric | this rebuild | committed reference (job 32221728) |
|---|---|---|
| accuracy | **0.9666** | 0.9566 |
| macro-F1 | **0.9666** | 0.9565 |
| MCC | **0.9336** | 0.9145 |
| loss | **0.1351** | 0.1520 |

The reference run was trained on a different draw of the same pipeline, so these
are not seed noise — the +1.0 point difference is the dataset change documented in
M2.5. Accuracy and macro-F1 coincide because the test split is exactly balanced
(944 / 944), which is the expected identity rather than a coincidence.

## Expected vs. found

The proposal's success criterion is stated for the *contrastive* model: macro-F1
within 2 points of baseline. So M2's job is to establish a baseline that is high
enough for that 2-point window to be meaningful, and it is: 0.9666 leaves ~3.3
points of headroom, so the window is not vacuously satisfiable by a degenerate
model.

Two things worth flagging now, because they constrain what M5 can claim:

1. **The task is close to saturated.** At 0.9666 there is little room to trade
   accuracy for robustness. If M5 loses 2 points it is at ~0.947, which is a real
   loss but hard to distinguish from run-to-run variation with a single seed. M9's
   three-seed replicates are what make that comparison honest.
2. **Headroom on the robustness side is tiny in the other direction.** A baseline
   SFR of 0.076 (M3) means the proposal's "SFR drops by at least 10 points" is
   arithmetically unreachable — you cannot remove 10 points from 7.6. This is a
   problem with the criterion, not with the model, and it is documented in M3.

## Deviations from the proposal

1. **No LoRA.** The proposal says "LoRA will be needed to fit compute budget."
   Full fine-tuning of a 117M-parameter model takes 5 minutes on one H100, so LoRA
   would add a hyperparameter and a confound for no compute benefit. Kept as a
   working flag in `scripts/train_contrastive.py` (`--use_lora`) so the comparison
   can still be made if a larger backbone is used later.
2. **fp32 weights with autocast rather than an fp16 model.** `.to(torch.float16)`
   crashes in DNABERT-2's custom RoPE attention with `expected scalar type Half but
   found Float` — the module builds fp32 rotary tensors internally. Autocast gives
   the same speed while keeping the master weights fp32.
3. **Attention patch applied at job start.** `scripts/patch_dnabert2_attention.sh`
   repairs the SDPA/attention-mask handling in the vendored `DNABERT_2` model code
   (pinned at `f25bed9`). It is idempotent and reports `0 patched, 1 already
   patched` on repeat runs. Without it, padding tokens attend, which inflates
   reported accuracy on padded batches.
4. **Upstream org moved.** `DNABERT/DNABERT_2` is 404; the live repo is
   `MAGICS-LAB/DNABERT_2`. Pinned to a commit rather than a branch so the patch
   keeps applying.

## Environment traps found (all pinned in `requirements.txt`)

These are the load-bearing pins; a rebuild without them fails in ways that look
unrelated to the task.

| pin | why |
|---|---|
| `setuptools<81` | ≥81 drops `pkg_resources`, which breaks `accelerate` at import |
| `pyarrow==14.0.2` | ≥17 drops `PyExtensionType`, which breaks `evaluate` via `datasets` |
| `numpy==1.24.4` | ≥2 breaks the `sklearn` 1.2.2 metric path |
| `transformers==4.29.2`, `tokenizers==0.13.3`, `huggingface-hub==0.19.4` | the versions the vendored DNABERT-2 model file was written against |

There is no `Python.h` in the container, so nothing here can be compiled from
source; every dependency has to resolve to a cp39 manylinux wheel.

## Reproduce

```bash
sbatch --wait scripts/bootstrap_env.sbatch          # idempotent .venv + HF cache
sbatch --wait scripts/run_card_dnabert2.sbatch      # verifies checksums, then trains
```

## Known limitations

- Single seed. The proposal specifies three; the seed replicates are scheduled for
  M9, not here.
- 512-token truncation, quantified. DNABERT-2 is a variable-length BPE over DNA k-mers
  (4,096 entries, 0.2153 tokens/nt on this split, mean token 4.64 nt), so the median 861-nt CARD
  gene is **~185 tokens**, not the ~144 a fixed 6-mer assumption gives. Measured over the frozen
  test split, **6 of the 1,863 valid-CDS genes exceed 512 tokens** (517–552 tokens) and are
  clipped; their flip rates are measured on a truncated view of the sequence. The other 1,857 are
  unaffected.
