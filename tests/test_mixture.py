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
    for ids, mask in zip(result["input_ids"], result["attention_mask"], strict=True):
        assert 2 <= len(ids) <= size
        assert mask == [1] * len(ids)


def test_mixture_recipes():
    configs = [mixture.recipe(name) for name in mixture.RECIPES]
    for key in ("tokenized_path", "output_dir", "model_name_or_path"):
        assert len({config[key] for config in configs}) == 2
    for config in configs:
        assert config["stage"] == "pt" and config["finetuning_type"] == "lora"
        assert config["do_eval"] and config["eval_dataset"] == "validation"
        assert config["num_train_epochs"] == 1 and "max_steps" not in config
        assert config["cutoff_len"] == 2048
    assert (
        configs[1]["freeze_vision_tower"] and configs[1]["freeze_multi_modal_projector"]
    )
