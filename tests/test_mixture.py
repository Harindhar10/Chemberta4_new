import json

import pytest

from training import prepare_mixture as mixture


class Tokenizer:
    eos_token_id = 0

    def apply_chat_template(self, messages, **kwargs):
        assert messages == [{"role": "user", "content": "hi"}]
        assert kwargs == {"tokenize": False, "add_generation_prompt": False}
        return "chat!\n"

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return [0 if c == "!" else ord(c) for c in text]


def test_chat_and_plain_text():
    chat = json.dumps([{"role": "user", "content": "hi"}])
    assert mixture.encode({"source": "instruction", "text": chat}, Tokenizer()) == [
        *map(ord, "chat"),
        0,
    ]
    for source in ("smiles", "fineweb", "chempile"):
        assert mixture.encode({"source": source, "text": "CC"}, Tokenizer()) == [
            67,
            67,
            0,
        ]
    with pytest.raises(ValueError):
        mixture.encode({"source": "instruction", "text": "[]"}, Tokenizer())


@pytest.mark.parametrize("size", [4, 5, 6, 9])
def test_packing_preserves_tokens_and_document_boundaries(size):
    rows = [{"source": "smiles", "text": text} for text in ("C", "CCCCCC")]
    result = mixture.pack(rows, Tokenizer(), size)
    assert [t for block in result["input_ids"] for t in block] == [67, 0] + [67] * 6 + [
        0
    ]
    for ids, mask, positions in zip(
        result["input_ids"],
        result["attention_mask"],
        result["position_ids"],
        strict=True,
    ):
        assert 2 <= len(ids) <= size
        assert len(mask) == len(positions) == len(ids)
        assert mask[0] == 1 and positions[0] == 0
        for i in range(1, len(ids)):
            # A new row starts right after each EOS (token 0).
            new = ids[i - 1] == 0
            assert mask[i] == mask[i - 1] + new
            assert positions[i] == (0 if new else positions[i - 1] + 1)


def test_packing_marks_rows():
    rows = [{"source": "smiles", "text": text} for text in ("C", "CC", "CCCC")]
    result = mixture.pack(rows, Tokenizer(), 6)
    assert result["attention_mask"] == [[1, 1, 2, 2, 2, 3], [1, 1, 1, 1]]
    assert result["position_ids"] == [[0, 1, 0, 1, 2, 0], [0, 1, 2, 3]]


def test_packing_records_sources():
    texts = (("smiles", "C"), ("fineweb", "CC"), ("smiles", "CCC"))
    rows = [{"source": source, "text": text} for source, text in texts]
    sources = mixture.source_names(rows)
    assert sources == ["fineweb", "smiles"]
    # 2 + 3 + 4 tokens in blocks of 8 leave one token, so the tail takes two.
    result = mixture.pack(rows, Tokenizer(), 8, ["chempile", *sources])
    assert result["source_ids"] == [[2, 2, 1, 1, 1, 2, 2], [2, 2]]
    for block, kinds in zip(result["input_ids"], result["source_ids"], strict=True):
        assert len(block) == len(kinds)


def test_mixture_recipes():
    configs = [mixture.recipe(name) for name in mixture.RECIPES]
    for key in ("tokenized_path", "output_dir", "model_name_or_path"):
        assert len({config[key] for config in configs}) == 2
    for config in configs:
        assert config["stage"] == "pt" and config["finetuning_type"] == "lora"
        assert config["do_eval"] and config["eval_dataset"] == "validation"
        assert config["num_train_epochs"] == 1 and "max_steps" not in config
        assert config["cutoff_len"] == 2048
        assert config["flash_attn"] == "sdpa"
    assert (
        configs[1]["freeze_vision_tower"] and configs[1]["freeze_multi_modal_projector"]
    )


def test_split_stats():
    texts = (("smiles", "C"), ("fineweb", "CC"), ("smiles", "CCC"))
    rows = [{"source": source, "text": text} for source, text in texts]
    sources = ["chempile", *mixture.source_names(rows)]
    data = mixture.pack(rows, Tokenizer(), 8, sources)
    stats = mixture.split_stats(rows, data, sources)
    assert stats["smiles"]["rows"] == 2 and stats["smiles"]["tokens"] == 6
    assert stats["fineweb"] == {"rows": 1, "tokens": 3, "token_share": 100 / 3}
    assert stats["chempile"]["tokens"] == 0
    assert sum(v["token_share"] for v in stats.values()) == pytest.approx(100)


def test_full_recipe_matches_lora_data():
    lora, full = mixture.recipe("qwen3_8b_lora"), mixture.recipe("qwen3_8b_full")
    for key in ("model_name_or_path", "model_revision", "cutoff_len", "seed"):
        assert full[key] == lora[key]
    assert full["finetuning_type"] == "full" and full["flash_attn"] == "sdpa"
    assert not any(key.startswith("lora_") for key in full)
    assert full["tokenized_path"] != lora["tokenized_path"]
    assert full["save_strategy"] == "no"
    deepspeed = json.loads((mixture.ROOT / full["deepspeed"]).read_text())
    assert deepspeed["zero_optimization"]["stage"] == 3
    assert deepspeed["zero_optimization"]["stage3_gather_16bit_weights_on_model_save"]
