"""Build a public adapter release from explicitly selected files."""

import json
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

if __package__:
    from . import prepare_mixture as mixture
else:
    import prepare_mixture as mixture

TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "special_tokens_map.json",
    "added_tokens.json",
    "merges.txt",
    "vocab.json",
)
PUBLIC_SETTINGS = [
    "model_name_or_path",
    "model_revision",
    "template",
    "stage",
    "finetuning_type",
    "lora_target",
    "lora_rank",
    "lora_alpha",
    "lora_dropout",
    "cutoff_len",
    "per_device_train_batch_size",
    "per_device_eval_batch_size",
    "gradient_accumulation_steps",
    "gradient_checkpointing",
    "bf16",
    "learning_rate",
    "lr_scheduler_type",
    "num_train_epochs",
    "seed",
    "logging_steps",
    "eval_steps",
]


def repository(api):
    account = api.whoami()
    access = account.get("auth", {}).get("accessToken") or {}
    if access.get("role") == "read":
        raise RuntimeError("HF_TOKEN requires model repository write access.")
    repo_id = f"{account['name']}/qwen3-8b-chem-lora"
    if api.repo_exists(repo_id) and api.model_info(repo_id).private:
        raise RuntimeError(f"{repo_id} is private. Refusing to change its visibility.")
    return repo_id


def model_card(config, results):
    base = config["model_name_or_path"]
    revision = config["model_revision"]
    return f"""---
base_model: {base}
library_name: peft
datasets:
- {mixture.DATASET}
pipeline_tag: text-generation
---

# Qwen3-8B chemistry LoRA

Continued causal language model pretraining on [{mixture.DATASET}](https://huggingface.co/datasets/{mixture.DATASET}/tree/{mixture.REVISION})
at revision `{mixture.REVISION}`. Base revision `{revision}`.

LoRA rank {config["lora_rank"]}, alpha {config["lora_alpha"]}, dropout {config["lora_dropout"]}.
See training_config.json for the recipe and metrics.json for final measurements.
Training loss {results["final/train_loss"]:.5g}. Reloaded validation loss
{results["reload/eval_loss"]:.5g}, perplexity {results["reload/eval_perplexity"]:.5g}.
Validation uses the mixture's held-out split and does not measure downstream chemistry performance.

## Inference

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

adapter = "{config["repo_id"]}"
tokenizer = AutoTokenizer.from_pretrained(adapter)
base = AutoModelForCausalLM.from_pretrained("{base}", revision="{revision}", dtype="auto", device_map="auto")
model = PeftModel.from_pretrained(base, adapter)
inputs = tokenizer("The molecular formula of water is", return_tensors="pt").to(model.device)
print(tokenizer.decode(model.generate(**inputs, max_new_tokens=32)[0], skip_special_tokens=True))
```
"""


def publish(api, repo_id, output, config, results):
    settings = {k: config[k] for k in PUBLIC_SETTINGS if k in config}
    settings.update(
        dataset=mixture.DATASET, dataset_revision=mixture.REVISION, repo_id=repo_id
    )
    with TemporaryDirectory() as directory:
        folder = Path(directory)
        for name in (
            "adapter_model.safetensors",
            "adapter_config.json",
            *TOKENIZER_FILES,
        ):
            source = output / name
            if name in TOKENIZER_FILES[2:] and not source.exists():
                continue
            if source.is_symlink() or not source.is_file() or not source.stat().st_size:
                raise RuntimeError(f"Invalid release file: {source}")
            shutil.copyfile(source, folder / name)
        (folder / "training_config.json").write_text(json.dumps(settings, indent=2))
        (folder / "metrics.json").write_text(
            json.dumps(results, indent=2, allow_nan=False)
        )
        (folder / "README.md").write_text(model_card(settings, results))
        for path in folder.iterdir():
            if path.suffix != ".safetensors":
                content = path.read_bytes()
                for key in ("HF_TOKEN", "WANDB_API_KEY"):
                    secret = os.getenv(key)
                    if secret and secret.encode() in content:
                        raise RuntimeError(f"Credential found in {path.name}")
        api.create_repo(repo_id, repo_type="model", private=False, exist_ok=True)
        if api.model_info(repo_id).private:
            raise RuntimeError(f"Expected a public repository at {repo_id}")
        return api.upload_folder(
            repo_id=repo_id,
            folder_path=directory,
            repo_type="model",
            commit_message="Publish validated Qwen3-8B chemistry LoRA adapter",
        ).oid
