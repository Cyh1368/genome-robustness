#!/usr/bin/env python3
"""Milestone M5: fine-tune with a contrastive objective on codon variants.

A fork of DNABERT_2/finetune/train.py kept in this repository rather than
patched into the clone: the clone is pinned to f25bed9 and gitignored, so edits
there would be invisible and unreproducible.

The idea from the proposal: for each training gene, a synonymous recoding x+
encodes the same protein and should land near it, while a missense recoding x-
encodes a different protein and should be pushed away. Both are nearly identical
strings, which is what makes x- an informative negative. Trained jointly with the
ordinary classification loss,

    L = L_cls + lambda * L_con

where L_con is InfoNCE: the anchor must pick its own positive out of a lineup of
that positive, its own destructive counterpart, and the other B-1 genes in the
batch.

Differences from the proposal, and why
  * The negative is a *missense* recoding, not a frameshift or a nonsense edit.
    A frameshift deletes a nucleotide and a nonsense edit changes three, so as
    negatives they are 30x weaker edits than the positive (see the M3 report:
    that mismatch makes the resulting robustness numbers uninterpretable).
    missense_recode touches exactly the same codon positions as
    synonymous_recode under the same seed, so the pair differs only in whether
    the amino acid changes. Frameshift/nonsense are still what M3 *evaluates*;
    this is about what is a fair training negative.
  * No LoRA. The proposal assumed LoRA would be needed for the compute budget,
    but full fine-tuning of DNABERT-2-117M takes about 5 minutes on one H100, so
    LoRA would only add a confound. The flag is kept and works.
  * Variants are generated once at dataset construction, not resampled per epoch.
    Cheaper and it makes runs comparable; noted as a limitation.
  * Rows that are not valid coding sequences get no contrastive term (masked out)
    rather than being dropped, so the classifier still sees them.

Contamination protocol
  * Variants are built from the train split only.
  * --no_test_eval stops the run from touching test.csv at all. Use it for the
    lambda / p sweep and select on dev loss; only the chosen configuration reads
    the test split, and it reads it once.

Usage (see scripts/run_card_contrastive.sbatch):
    python scripts/train_contrastive.py \
        --model_name_or_path zhihan1996/DNABERT-2-117M \
        --data_path data/frozen/card_amr_binary_v1 \
        --lambda_con 1.0 --recoding_p 0.3 --temperature 0.1 \
        --no_test_eval --output_dir outputs/...
"""
from __future__ import annotations

import copy
import csv
import json
import logging
import os
import random
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import torch
import transformers
from torch.utils.data import Dataset
from transformers import Trainer, TrainingArguments

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_robustness import last_layer       # noqa: E402
from variants import (  # noqa: E402
    is_valid_cds,
    missense_recode,
    synonymous_recode,
)

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# arguments
# --------------------------------------------------------------------------- #
@dataclass
class ModelArguments:
    model_name_or_path: str = field(default="zhihan1996/DNABERT-2-117M")
    use_lora: bool = field(default=False)
    lora_r: int = field(default=8)
    lora_alpha: int = field(default=32)
    lora_dropout: float = field(default=0.05)
    lora_target_modules: str = field(default="query,value")


@dataclass
class DataArguments:
    data_path: str = field(default=None)
    recoding_p: float = field(default=0.3,
                              metadata={"help": "fraction of recodable codons edited"})
    variant_seed: int = field(default=0)
    hard_positives: Optional[str] = field(
        default=None,
        metadata={"help": "TSV from mine_hard_positives.py; replaces the random "
                          "synonymous positive with the mined one (M6)"})


@dataclass
class ContrastiveTrainingArguments(TrainingArguments):
    cache_dir: Optional[str] = field(default=None)
    run_name: str = field(default="run")
    optim: str = field(default="adamw_torch")
    model_max_length: int = field(default=512)
    learning_rate: float = field(default=3e-5)
    warmup_steps: int = field(default=50)
    weight_decay: float = field(default=0.01)
    save_total_limit: int = field(default=2)
    load_best_model_at_end: bool = field(default=True)
    # Must stay False. The Trainer's default True inspects the model's forward
    # signature and drops any column not in it, which would silently delete
    # a_ids/p_ids/n_ids/con_mask before the collator ever sees them.
    remove_unused_columns: bool = field(default=False)
    output_dir: str = field(default="output")
    seed: int = field(default=42)
    # contrastive
    lambda_con: float = field(default=1.0, metadata={"help": "0.0 recovers the M2 baseline"})
    temperature: float = field(default=0.1)
    use_destructive_negatives: bool = field(
        default=True,
        metadata={"help": "False drops the explicit missense negative from the InfoNCE "
                          "candidate set, leaving only the synonym pair and other "
                          "in-batch anchors. This is the proposal's ablation: does "
                          "pushing destructively-edited sequences away actually buy "
                          "anything, or is pulling synonymous ones together enough?"})
    no_test_eval: bool = field(
        default=False,
        metadata={"help": "never read test.csv; use for hyperparameter selection"})
    save_model: bool = field(default=True)


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
def load_hard_positives(path: str) -> dict:
    """index -> mined hard positive, from mine_hard_positives.py output."""
    out = {}
    with open(path) as f:
        for row in csv.DictReader(f, delimiter="\t"):
            out[int(row["index"])] = row["hard_positive"]
    return out


def build_variants(texts: Sequence[str], p: float, seed: int,
                   hard: Optional[dict] = None):
    """Per-row (positive, negative, has_variants).

    Same seed for both generators, so they edit the same codon positions, and the
    positive is passed to missense_recode as `reference` so the negative also matches
    its per-codon Hamming distance. The pair therefore differs ONLY in whether the
    amino acid changes. Before that reference existed the negative was ~2x larger and
    ~95% of them carried premature stops, so the InfoNCE term was substantially
    teaching "push away sequences containing stop codons"; see
    INVALIDATION_missense_recode.md.
    """
    positives, negatives, valid = [], [], []
    for i, seq in enumerate(texts):
        if not is_valid_cds(seq):
            positives.append(seq)
            negatives.append(seq)
            valid.append(False)
            continue
        key = f"{seed}:{i}:{p}"
        if hard is not None and i in hard:
            pos = hard[i]
        else:
            pos = synonymous_recode(seq, p, random.Random(key))
        positives.append(pos)
        # reference=pos makes the negative change exactly as many nucleotides as the
        # positive, and it can never introduce a stop codon. Without this the
        # contrastive term was partly teaching "push away sequences containing
        # premature stops" rather than anything about protein consequence; see
        # INVALIDATION_missense_recode.md.
        negatives.append(missense_recode(seq, p, random.Random(key), reference=pos))
        valid.append(True)
    return positives, negatives, valid


class ContrastiveDataset(Dataset):
    """Anchor, synonymous positive, missense negative, and a per-row mask.

    with_variants=False gives an anchor-only dataset. Evaluation uses that: the
    model only ever sees the anchor at inference, and building variants for the
    dev/test splits would be wasted work -- and for the test split it is also
    exactly the kind of unnecessary contact with held-out data to avoid.
    """

    def __init__(self, data_path: str, tokenizer, model_max_length: int,
                 p: float = 0.3, variant_seed: int = 0, with_variants: bool = True,
                 hard_positives: Optional[str] = None):
        with open(data_path) as f:
            data = list(csv.reader(f))[1:]
        texts = [d[0] for d in data]
        self.labels = [int(d[1]) for d in data]
        self.with_variants = with_variants

        if with_variants:
            hard = load_hard_positives(hard_positives) if hard_positives else None
            pos, neg, valid = build_variants(texts, p, variant_seed, hard)
            self.n_hard = sum(1 for i in range(len(texts))
                              if hard and i in hard and valid[i])
            self.n_with_variants = sum(valid)
            self.mask = torch.tensor(valid, dtype=torch.float32)
        else:
            pos, neg = texts, texts
            self.n_with_variants = 0
            self.mask = torch.zeros(len(texts), dtype=torch.float32)

        def encode(seqs):
            return tokenizer(seqs, return_tensors="pt", padding="longest",
                             max_length=model_max_length, truncation=True)

        a = encode(texts)
        self.a_ids, self.a_mask = a["input_ids"], a["attention_mask"]
        if with_variants:
            pp, nn = encode(pos), encode(neg)
            self.p_ids, self.p_mask = pp["input_ids"], pp["attention_mask"]
            self.n_ids, self.n_mask = nn["input_ids"], nn["attention_mask"]
        self.num_labels = len(set(self.labels))

    def __len__(self):
        return len(self.a_ids)

    def __getitem__(self, i):
        item = dict(a_ids=self.a_ids[i], a_mask=self.a_mask[i],
                    labels=self.labels[i])
        if self.with_variants:
            item.update(p_ids=self.p_ids[i], p_mask=self.p_mask[i],
                        n_ids=self.n_ids[i], n_mask=self.n_mask[i],
                        con_mask=self.mask[i])
        return item


@dataclass
class ContrastiveCollator:
    """Pads anchor/positive/negative to one common width and stacks them.

    The three blocks must share a width before torch.cat, so they are padded to
    the maximum over all three rather than each to its own longest.
    """

    tokenizer: transformers.PreTrainedTokenizer

    def __call__(self, instances):
        pad_id = self.tokenizer.pad_token_id
        keys = [("a_ids", "a_mask")]
        if "p_ids" in instances[0]:
            keys += [("p_ids", "p_mask"), ("n_ids", "n_mask")]

        width = max(int(inst[ik].shape[0]) for inst in instances for ik, _ in keys)
        ids_blocks, mask_blocks = [], []
        for ik, mk in keys:
            ids = torch.nn.utils.rnn.pad_sequence(
                [inst[ik] for inst in instances], batch_first=True, padding_value=pad_id)
            masks = torch.nn.utils.rnn.pad_sequence(
                [inst[mk] for inst in instances], batch_first=True, padding_value=0)
            if ids.shape[1] < width:
                extra = width - ids.shape[1]
                ids = torch.nn.functional.pad(ids, (0, extra), value=pad_id)
                masks = torch.nn.functional.pad(masks, (0, extra), value=0)
            ids_blocks.append(ids)
            mask_blocks.append(masks)

        out = dict(
            input_ids=torch.cat(ids_blocks, 0),
            attention_mask=torch.cat(mask_blocks, 0),
            labels=torch.tensor([inst["labels"] for inst in instances], dtype=torch.long),
        )
        if len(keys) == 3:
            out["con_mask"] = torch.tensor([inst["con_mask"] for inst in instances],
                                           dtype=torch.float32)
        return out


# --------------------------------------------------------------------------- #
# metrics
# --------------------------------------------------------------------------- #
def make_compute_metrics():
    """macro-F1 / accuracy / MCC on the anchor rows.

    The project's headline capability metric is macro-F1, and the restated success
    criterion is "macro-F1 within 2 points of baseline", so the trainer has to
    report it or the criterion cannot be evaluated at all. The DNABERT-2 train.py
    this file is forked from had this; the fork dropped it, which is why the
    lambda sweep reports dev_loss but no dev_f1.

    metric_for_best_model is deliberately left at its default (loss) so adding
    these does not change which checkpoint load_best_model_at_end picks -- the
    sweep arms stay comparable to each other.
    """
    from sklearn.metrics import (accuracy_score, f1_score,
                                 matthews_corrcoef)

    def f(eval_pred):
        logits, labels = eval_pred
        # Defensive: HF hands compute_metrics every non-loss model output, so a
        # model that returns extras arrives here as a tuple.
        if isinstance(logits, (tuple, list)):
            logits = logits[0]
        logits = np.asarray(logits)
        labels = np.asarray(labels).reshape(-1)
        pred = np.argmax(logits, axis=-1)
        return {
            "accuracy": accuracy_score(labels, pred),
            "f1": f1_score(labels, pred, average="macro"),
            "matthews_correlation": matthews_corrcoef(labels, pred),
        }
    return f


# --------------------------------------------------------------------------- #
# model helpers
# --------------------------------------------------------------------------- #
def masked_mean_pool(hidden, attention_mask):
    """Attention-masked mean of a (B, L, H) hidden-state tensor.

    Not pooler_output: the checkpoint's bert.pooler.dense is randomly
    initialised at load (the pretrained model is a masked-LM), so the pooler is
    an untrained head rather than a representation.

    Callers must pass last_layer(out.hidden_states), not out.hidden_states[-1];
    see that helper's docstring for the bug it prevents. This mattered here
    specifically because the InfoNCE term is computed from these vectors, so a
    wrong pool makes the contrastive loss a function of batch composition.
    """
    mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
    return (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)


def info_nce(h, mask, temperature, use_destructive: bool = True):
    """h is (3B, H): anchors, then positives, then negatives.

    With ``use_destructive=False`` the negative block is left out of the candidate set
    entirely, so the only things an anchor must discriminate against are its own
    synonymous partner and the other anchors' positives. That is the proposal's
    "train a version of the model with destructive variants removed from the loss" and
    it is the only way to say whether the missense term is doing work or just adding a
    second gradient of similar size. Note the anchor block is still encoded and still
    contributes in-batch negatives, so the two settings see the same number of forward
    rows and differ in exactly one thing: whether x- is a candidate.
    """
    b = h.shape[0] // 3
    h = torch.nn.functional.normalize(h, dim=-1)
    a, p, n = h[:b], h[b:2 * b], h[2 * b:]
    if use_destructive:
        # Lineup for anchor b: its own positive, every negative (including its own
        # destructive counterpart), and the other anchors. The anchor itself is
        # masked out -- it would trivially win and flatten the loss.
        cands = torch.cat([p, n, a], dim=0)
        self_col = 2 * b + torch.arange(b, device=h.device)
    else:
        # No destructive candidates: positives, then the anchor block serving purely as
        # in-batch negatives. The self column shifts back by b accordingly.
        cands = torch.cat([p, a], dim=0)
        self_col = b + torch.arange(b, device=h.device)
    sim = a @ cands.t() / temperature
    sim = sim.scatter(1, self_col[:, None], float("-inf"))
    targets = torch.arange(b, device=h.device)
    per = torch.nn.functional.cross_entropy(sim, targets, reduction="none")
    if mask.sum() == 0:
        return per.sum() * 0.0
    return (per * mask).sum() / mask.sum()


class ContrastiveTrainer(Trainer):
    """Trainer with L = L_cls + lambda * L_con, plus collapse diagnostics."""

    def __init__(self, *args, lambda_con=1.0, temperature=0.1,
                 use_destructive_negatives=True, **kwargs):
        super().__init__(*args, **kwargs)
        self.lambda_con = lambda_con
        self.temperature = temperature
        self.use_destructive_negatives = use_destructive_negatives
        self._stats: dict[str, list[float]] = {"loss_cls": [], "loss_con": [],
                                               "emb_std": [], "mean_cos": []}

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        # labels must not reach the model: BertForSequenceClassification computes
        # its own cross-entropy when handed them, and it would see the 3B-row
        # stacked batch against B labels and raise.
        labels = inputs.pop("labels")
        b = labels.shape[0]
        con_mask = inputs.pop("con_mask", None)
        # An absent con_mask means an anchor-only batch, i.e. evaluation: the
        # dev/test datasets carry no variants. transformers 4.29 routes eval
        # through compute_loss too, so this branch is hit during evaluation and
        # must not try to build a contrastive term. Reporting the classification
        # loss alone also makes dev_loss comparable across lambda, which is what
        # the sweep selects on -- otherwise a larger lambda would look worse
        # purely because its penalty term is bigger.
        anchor_only = con_mask is None

        # Hidden states are requested only when the contrastive term actually
        # needs them. Requesting them unconditionally breaks evaluation: 4.29's
        # prediction_step builds "logits" as every non-loss output
        # (tuple(v for k, v in outputs.items() if k not in ignore_keys + ["loss"])),
        # so output_hidden_states=True makes predictions the PAIR (logits,
        # hidden_states) and compute_metrics then dies on an inhomogeneous array.
        # It also wastes memory holding 13 layers of activations during eval.
        need_hidden = (not anchor_only) and self.lambda_con != 0.0
        # One forward over the stacked 3B batch; hidden states are reused for the
        # contrastive term so the objective costs one pass, not two.
        outputs = model(**inputs, output_hidden_states=need_hidden)
        # logits are 3B rows while labels exist only for the anchor block.
        loss_cls = torch.nn.functional.cross_entropy(outputs.logits[:b], labels)

        if anchor_only or self.lambda_con == 0.0:
            loss, loss_con = loss_cls, torch.zeros((), device=loss_cls.device)
        else:
            h = masked_mean_pool(last_layer(outputs.hidden_states),
                               inputs["attention_mask"])
            loss_con = info_nce(h, con_mask, self.temperature,
                                self.use_destructive_negatives)
            loss = loss_cls + self.lambda_con * loss_con

        # Collapse guard. If embeddings collapse to a point, emb_std -> 0 and
        # mean_cos -> 1, and every flip rate would look perfect for the wrong
        # reason. The proposal names this failure mode explicitly.
        with torch.no_grad():
            if not anchor_only and self.lambda_con != 0.0:
                anchors = torch.nn.functional.normalize(h[:b], dim=-1)
                self._stats["emb_std"].append(float(h[:b].std()))
                cos = anchors @ anchors.t()
                off = cos[~torch.eye(b, dtype=torch.bool, device=cos.device)]
                self._stats["mean_cos"].append(float(off.mean()) if b > 1 else float("nan"))
            self._stats["loss_cls"].append(float(loss_cls))
            self._stats["loss_con"].append(float(loss_con))
        return (loss, outputs) if return_outputs else loss

    def log(self, logs, *args, **kwargs):
        # Collapse guard: if embeddings collapse to a point, emb_std -> 0 and
        # mean_cos -> 1, and SFR would look perfect for the wrong reason.
        if self._stats["emb_std"]:
            logs["con/loss_cls"] = round(float(np.mean(self._stats["loss_cls"][-50:])), 5)
            logs["con/loss_con"] = round(float(np.mean(self._stats["loss_con"][-50:])), 5)
            logs["con/emb_std"] = round(float(np.mean(self._stats["emb_std"][-50:])), 5)
            logs["con/mean_cos"] = round(float(np.nanmean(self._stats["mean_cos"][-50:])), 5)
        return super().log(logs, *args, **kwargs)


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main():
    parser = transformers.HfArgumentParser(
        (ModelArguments, DataArguments, ContrastiveTrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    logging.basicConfig(level=logging.INFO)
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        model_args.model_name_or_path, cache_dir=training_args.cache_dir,
        model_max_length=training_args.model_max_length, padding_side="right",
        use_fast=True, trust_remote_code=True)
    if "InstaDeepAI" in model_args.model_name_or_path:
        tokenizer.eos_token = tokenizer.pad_token

    def load(split, want_variants):
        path = os.path.join(data_args.data_path, f"{split}.csv")
        return ContrastiveDataset(path, tokenizer, training_args.model_max_length,
                                  data_args.recoding_p, data_args.variant_seed,
                                  with_variants=want_variants,
                                  hard_positives=(data_args.hard_positives
                                                  if want_variants else None))

    train_dataset = load("train", True)
    # Evaluation is anchor-only: the model never sees a variant at inference, and
    # this keeps the dev/test splits from being tokenised into a 3-row-per-gene
    # batch that would not line up with the labels.
    dev_dataset = load("dev", False)
    test_dataset = None if training_args.no_test_eval else load("test", False)
    print(f"train rows={len(train_dataset)} with_variants={train_dataset.n_with_variants} "
          f"({train_dataset.n_with_variants / len(train_dataset):.1%}); "
          f"hard-mined positives={getattr(train_dataset, 'n_hard', 0)}; "
          f"dev rows={len(dev_dataset)} (anchor-only); "
          f"test rows={0 if test_dataset is None else len(test_dataset)} "
          f"({'not read' if test_dataset is None else 'anchor-only, read once'})")

    model = transformers.AutoModelForSequenceClassification.from_pretrained(
        model_args.model_name_or_path, cache_dir=training_args.cache_dir,
        num_labels=train_dataset.num_labels, trust_remote_code=True)

    if model_args.use_lora:
        from peft import LoraConfig, get_peft_model
        model = get_peft_model(model, LoraConfig(
            r=model_args.lora_r, lora_alpha=model_args.lora_alpha,
            target_modules=list(model_args.lora_target_modules.split(",")),
            bias="none", task_type="SEQ_CLS", inference_mode=False))
        model.print_trainable_parameters()

    trainer = ContrastiveTrainer(
        model=model, tokenizer=tokenizer, args=training_args,
        lambda_con=training_args.lambda_con, temperature=training_args.temperature,
        use_destructive_negatives=training_args.use_destructive_negatives,
        train_dataset=train_dataset, eval_dataset=dev_dataset,
        compute_metrics=make_compute_metrics(),
        data_collator=ContrastiveCollator(tokenizer))

    trainer.train()
    trainer.save_state()
    if training_args.save_model:
        trainer.save_model(training_args.output_dir)

    results = {"run_name": training_args.run_name,
               "lambda_con": training_args.lambda_con,
               "temperature": training_args.temperature,
               "recoding_p": data_args.recoding_p,
               "variant_seed": data_args.variant_seed,
               "hard_positives": data_args.hard_positives,
               "train_rows_hard_mined": getattr(train_dataset, "n_hard", 0),
               "seed": training_args.seed,
               "model_name_or_path": model_args.model_name_or_path,
               "data_path": data_args.data_path,
               "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "train_rows": len(train_dataset),
               "train_rows_with_variants": train_dataset.n_with_variants,
               "collapse_guard": {
                   "emb_std": round(float(np.mean(trainer._stats["emb_std"][-200:])), 6),
                   "mean_cos": round(float(np.nanmean(trainer._stats["mean_cos"][-200:])), 6),
                   "loss_cls": round(float(np.mean(trainer._stats["loss_cls"][-200:])), 6),
                   "loss_con": round(float(np.mean(trainer._stats["loss_con"][-200:])), 6)}}

    results["dev"] = trainer.evaluate(eval_dataset=dev_dataset, metric_key_prefix="dev")
    if test_dataset is not None:
        results["test"] = trainer.evaluate(eval_dataset=test_dataset, metric_key_prefix="test")
    else:
        results["test"] = "skipped (--no_test_eval; hyperparameter-selection run)"

    out = Path(training_args.output_dir) / "results" / f"{training_args.run_name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2, default=str) + "\n")
    print(json.dumps(results, indent=2, default=str))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
