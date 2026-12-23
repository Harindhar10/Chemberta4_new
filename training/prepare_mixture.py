"""Build LlamaFactory tokenized_path datasets, one per Qwen tokenizer."""

import json
import random
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
RECIPES = ("qwen3_8b_lora", "qwen38_27b_lora")
DATASET = "sauravroy34/chem_mixture_tokens_100000"
REVISION = "8457b4507a8542ad73ca997513605ed939799262"
SPLITS = {"train": ("train", 1554), "valid": ("validation", 188)}


def recipe(name):
    return yaml.safe_load((ROOT / name / "pretrain.yaml").read_text())


def encode(row, tokenizer):
    text = row["text"]
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Empty mixture text")
    if row["source"] == "instruction":
        messages = json.loads(text)
        if (
            not isinstance(messages, list)
            or not messages
            or not all(
                isinstance(m, dict)
                and m.get("role")
                and isinstance(m.get("content"), str)
                for m in messages
            )
        ):
            raise ValueError("Expected a nonempty conversation")
        # Qwen templates leave a newline after the final end-of-message token.
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        ).rstrip()
    ids = tokenizer.encode(text, add_special_tokens=False)
    if not ids or ids[-1] != tokenizer.eos_token_id:
        ids.append(tokenizer.eos_token_id)
    return ids


def pack(rows, tokenizer, length):
    tokens = [token for row in rows for token in encode(row, tokenizer)]
    blocks = [tokens[i : i + length] for i in range(0, len(tokens), length)]
    # A single token has no causal training target.
    if len(blocks) > 1 and len(blocks[-1]) == 1:
        blocks[-1].insert(0, blocks[-2].pop())
    return {"input_ids": blocks, "attention_mask": [[1] * len(b) for b in blocks]}


def prepare(raw, config):
    from datasets import Dataset, DatasetDict
    from transformers import AutoTokenizer

    model = config["model_name_or_path"]
    tokenizer = AutoTokenizer.from_pretrained(model, revision=config["model_revision"])
    if (
        tokenizer.eos_token_id is None
        or tokenizer.pad_token_id == tokenizer.eos_token_id
    ):
        raise ValueError("Expected a distinct EOS token for causal training")
    result = DatasetDict()
    for source, (target, count) in SPLITS.items():
        rows = list(raw[source])
        if len(rows) != count:
            raise ValueError(f"Expected {count} rows in {source}, got {len(rows)}")
        if source == "train":
            random.Random(config["seed"]).shuffle(rows)
        data = pack(rows, tokenizer, config["cutoff_len"])
        result[target] = Dataset.from_dict(data)
        print(
            model,
            target,
            count,
            "rows,",
            sum(map(len, data["input_ids"])),
            "tokens,",
            len(result[target]),
            "blocks",
            flush=True,
        )
    result.save_to_disk(str(ROOT / config["tokenized_path"]))


def main():
    from datasets import load_dataset

    raw = load_dataset(DATASET, revision=REVISION)
    for name in RECIPES:
        prepare(raw, recipe(name))


if __name__ == "__main__":
    main()
