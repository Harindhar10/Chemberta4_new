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
SOURCES_FILE = "sources.json"
STATS_FILE = "mixture_stats.json"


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


def source_names(*splits):
    """Sorted source names, shared by every split so their ids agree."""
    return sorted({row["source"] for rows in splits for row in rows})


def pack(rows, tokenizer, length, sources=None):
    """Pack rows into blocks, recording which row each token belongs to.

    attention_mask holds row indices 1, 2, 3... restarting in every block, and
    position_ids restart at each row and block. document_collator turns the
    indices into a block-diagonal causal mask; a stock collator would read
    them as plain ones and let rows attend to each other. source_ids gives
    each token's position in sources, for per-source losses.
    """
    sources = sources or source_names(rows)
    tokens, owners, kinds = [], [], []
    for index, row in enumerate(rows):
        ids = encode(row, tokenizer)
        tokens += ids
        owners += [index] * len(ids)
        kinds += [sources.index(row["source"])] * len(ids)
    blocks, groups, source_ids = (
        [values[i : i + length] for i in range(0, len(values), length)]
        for values in (tokens, owners, kinds)
    )
    # A single token has no causal training target.
    if len(blocks) > 1 and len(blocks[-1]) == 1:
        for parts in (blocks, groups, source_ids):
            parts[-1].insert(0, parts[-2].pop())
    masks, positions = [], []
    for group in groups:
        mask, position = [1], [0]
        for previous, owner in zip(group, group[1:]):
            new = owner != previous
            mask.append(mask[-1] + new)
            position.append(0 if new else position[-1] + 1)
        masks.append(mask)
        positions.append(position)
    return {
        "input_ids": blocks,
        "attention_mask": masks,
        "position_ids": positions,
        "source_ids": source_ids,
    }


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
    stats = {}
    sources = source_names(*(raw[split] for split in SPLITS))
    for source, (target, count) in SPLITS.items():
        rows = list(raw[source])
        if len(rows) != count:
            raise ValueError(f"Expected {count} rows in {source}, got {len(rows)}")
        if source == "train":
            random.Random(config["seed"]).shuffle(rows)
        data = pack(rows, tokenizer, config["cutoff_len"], sources)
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
        stats[target] = split_stats(rows, data, sources)
        for name, values in stats[target].items():
            print(
                f"  {name}: {values['rows']} rows, {values['tokens']} tokens,",
                f"{values['token_share']:.2f}% of tokens",
                flush=True,
            )
    output = ROOT / config["tokenized_path"]
    result.save_to_disk(str(output))
    (output / SOURCES_FILE).write_text(json.dumps(sources))
    (output / STATS_FILE).write_text(json.dumps(stats, indent=2))


def split_stats(rows, data, sources):
    """Rows, packed tokens and token share (%) per source for one split."""
    kinds = [kind for block in data["source_ids"] for kind in block]
    return {
        name: {
            "rows": sum(row["source"] == name for row in rows),
            "tokens": kinds.count(index),
            "token_share": 100 * kinds.count(index) / len(kinds),
        }
        for index, name in enumerate(sources)
    }


def load_sources(config):
    """Source names saved with a recipe's tokenized data, in source_ids order."""
    return json.loads((ROOT / config["tokenized_path"] / SOURCES_FILE).read_text())


def load_stats(config):
    """Per-split mixture statistics saved with a recipe's tokenized data."""
    return json.loads((ROOT / config["tokenized_path"] / STATS_FILE).read_text())


def main(names=RECIPES):
    from datasets import load_dataset

    raw = load_dataset(DATASET, revision=REVISION)
    for name in names:
        prepare(raw, recipe(name))


if __name__ == "__main__":
    main()
