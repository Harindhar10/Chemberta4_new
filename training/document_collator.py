"""Keep attention inside each mixture row of a packed block.

prepare_mixture.pack stores row indices in attention_mask. LlamaFactory's
pretraining stage would hand them to DataCollatorForLanguageModeling, which
treats any nonzero value as 1, so tokens would attend across rows.
isolate_documents() swaps in DocumentCollator, which builds a block-diagonal
causal 4D mask instead. It also swaps in a trainer that logs train and
validation loss separately for each mixture source.

Standalone training: python document_collator.py qwen3_8b_lora/pretrain.yaml
"""

import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import yaml

IGNORE = -100
# Tokens per cross-entropy chunk, bounding the float32 copy of the logits.
CHUNK = 512


@dataclass
class DocumentCollator:
    pad_token_id: int
    dtype: object

    def __call__(self, features):
        import torch
        from llamafactory.data.collator import prepare_4d_attention_mask

        width = max(len(feature["input_ids"]) for feature in features)

        def pad(key, value):
            return torch.tensor(
                [
                    list(feature[key]) + [value] * (width - len(feature[key]))
                    for feature in features
                ]
            )

        input_ids = pad("input_ids", self.pad_token_id)
        documents = pad("attention_mask", 0)
        labels = input_ids.clone()
        # The model predicts labels[t + 1] from position t. Without a target at a
        # row's first token, the previous row's EOS predicts nothing in it.
        starts = torch.zeros_like(documents, dtype=torch.bool)
        starts[:, 1:] = documents[:, 1:] != documents[:, :-1]
        labels[(documents == 0) | starts] = IGNORE
        return {
            "input_ids": input_ids,
            "position_ids": pad("position_ids", 0),
            "source_ids": pad("source_ids", -1),
            "labels": labels,
            "attention_mask": prepare_4d_attention_mask(documents, self.dtype),
        }


def check(config):
    """Refuse models whose attention would ignore or reshape a custom 4D mask."""
    if config._attn_implementation not in ("sdpa", "eager"):
        raise ValueError(
            f"Document isolation needs sdpa or eager attention, not "
            f"{config._attn_implementation}; set flash_attn: sdpa."
        )
    for part in (config, getattr(config, "text_config", None)):
        kinds = set(getattr(part, "layer_types", None) or ())
        if kinds - {"full_attention"}:
            raise ValueError(
                f"Layer types {sorted(kinds)} would not honor the document mask."
            )


class SourceTotals:
    """Token-weighted loss sums and counts per source since the last log."""

    def __init__(self, sources):
        self.sources = sources
        self.sums = self.counts = None

    def add(self, logits, labels, source_ids):
        import torch
        import torch.nn.functional as F

        # Position t predicts labels[t + 1], which belongs to source_ids[t + 1].
        logits, labels, kinds = logits[:, :-1], labels[:, 1:], source_ids[:, 1:]
        if self.sums is None:
            self.allocate(logits.device)
        with torch.no_grad():
            for start in range(0, labels.shape[1], CHUNK):
                part = slice(start, start + CHUNK)
                target = labels[:, part].flatten()
                keep = target != IGNORE
                losses = F.cross_entropy(
                    logits[:, part].detach().float().flatten(0, 1)[keep],
                    target[keep],
                    reduction="none",
                )
                kind = kinds[:, part].flatten()[keep].to(self.sums.device)
                self.sums.index_add_(0, kind, losses.double())
                self.counts.index_add_(0, kind, torch.ones_like(kind))

    def allocate(self, device):
        import torch

        size = len(self.sources)
        self.sums = torch.zeros(size, dtype=torch.float64, device=device)
        self.counts = torch.zeros(size, dtype=torch.long, device=device)

    def pop(self):
        """Mean loss per source with tokens since the last call, then reset.

        Under torch.distributed every rank calls Trainer.log at the same points,
        so the totals are summed across ranks, including ranks with no tokens.
        """
        import torch
        import torch.distributed as dist

        distributed = dist.is_available() and dist.is_initialized()
        if self.sums is None:
            if not distributed:
                return {}
            cuda = torch.cuda.is_available()
            self.allocate(f"cuda:{torch.cuda.current_device()}" if cuda else "cpu")
        if distributed:
            dist.all_reduce(self.sums)
            dist.all_reduce(self.counts)
        sums, counts = self.sums.tolist(), self.counts.tolist()
        self.sums = self.counts = None
        return {
            name: total / count
            for name, total, count in zip(self.sources, sums, counts, strict=True)
            if count
        }


def source_loss_trainer(base, sources):
    """Subclass LlamaFactory's trainer to log loss per mixture source."""

    class SourceLossTrainer(base):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.source_totals = {
                mode: SourceTotals(sources) for mode in ("train", "eval")
            }

        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            source_ids = inputs.pop("source_ids")
            loss, outputs = super().compute_loss(
                model, inputs, return_outputs=True, **kwargs
            )
            mode = "train" if model.training else "eval"
            self.source_totals[mode].add(
                outputs["logits"], inputs["labels"], source_ids
            )
            return (loss, outputs) if return_outputs else loss

        def log(self, logs, *args, **kwargs):
            # evaluate() logs and then returns this same dict, so the values
            # also reach eval_results.json.
            if "eval_loss" in logs:
                for name, value in self.source_totals["eval"].pop().items():
                    logs[f"eval_loss_{name}"] = value
                    logs[f"eval_perplexity_{name}"] = math.exp(value)
            else:
                for name, value in self.source_totals["train"].pop().items():
                    logs[f"loss_{name}"] = value
            super().log(logs, *args, **kwargs)

    return SourceLossTrainer


def isolate_documents(sources):
    """Patch LlamaFactory's pretraining workflow to use DocumentCollator.

    Also log per-source losses, named by sources in source_ids order.
    """
    from llamafactory.train.pt import workflow

    load_model = workflow.load_model
    loaded = {}

    def checked_model(*args, **kwargs):
        model = load_model(*args, **kwargs)
        check(model.config)
        loaded["dtype"] = model.dtype
        return model

    def collator(tokenizer, mlm):
        if mlm or "dtype" not in loaded:
            raise RuntimeError("Expected causal pretraining after model loading.")
        return DocumentCollator(tokenizer.pad_token_id, loaded["dtype"])

    workflow.load_model = checked_model
    workflow.DataCollatorForLanguageModeling = collator
    workflow.CustomTrainer = source_loss_trainer(workflow.CustomTrainer, sources)


def main(path):
    from llamafactory.train.tuner import run_exp

    config = yaml.safe_load(Path(path).read_text())
    # Written by prepare_mixture.prepare next to the tokenized splits.
    sources = Path(config["tokenized_path"]) / "sources.json"
    isolate_documents(json.loads(sources.read_text()))
    run_exp(args=config)


if __name__ == "__main__":
    main(*sys.argv[1:])
