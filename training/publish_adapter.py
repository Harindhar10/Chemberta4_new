"""Build public Hub releases (LoRA adapter or full model) from selected files."""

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
    "warmup_steps",
    "weight_decay",
    "num_train_epochs",
    "seed",
    "logging_steps",
    "eval_steps",
    "world_size",
]
LORA_REPO = "qwen3-8b-chem-lora"
FULL_REPO = "Qwen3-8B-Data-Mixture-1"
FULL_TITLE = "Qwen3-8B Data Mixture 1"


def repository(api, name=LORA_REPO):
    account = api.whoami()
    access = account.get("auth", {}).get("accessToken") or {}
    if access.get("role") == "read":
        raise RuntimeError("HF_TOKEN requires model repository write access.")
    repo_id = f"{account['name']}/{name}"
    if api.repo_exists(repo_id) and api.model_info(repo_id).private:
        raise RuntimeError(f"{repo_id} is private. Refusing to change its visibility.")
    return repo_id


def weight_files(output):
    """Saved full-model weight files: safetensors shards and their index."""
    names = sorted(path.name for path in output.glob("model*.safetensors"))
    if (output / "model.safetensors.index.json").exists():
        names.append("model.safetensors.index.json")
    return names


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


def mixture_table(stats):
    train, valid = stats["train"], stats["validation"]
    lines = [
        "| Source | Train rows | Train tokens | Train token share | Validation rows | Validation tokens |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, values in train.items():
        other = valid.get(name, {"rows": 0, "tokens": 0})
        lines.append(
            f"| {name} | {values['rows']:,} | {values['tokens']:,} | "
            f"{values['token_share']:.2f}% | {other['rows']:,} | {other['tokens']:,} |"
        )
    rows = sum(v["rows"] for v in train.values())
    tokens = sum(v["tokens"] for v in train.values())
    lines.append(
        f"| **Total** | {rows:,} | {tokens:,} | 100% | "
        f"{sum(v['rows'] for v in valid.values()):,} | "
        f"{sum(v['tokens'] for v in valid.values()):,} |"
    )
    return "\n".join(lines)


def source_table(results, sources):
    lines = ["| Source | Validation loss | Validation perplexity |", "| --- | ---: | ---: |"]
    for name in sources:
        loss = results.get(f"reload/eval_loss_{name}")
        if loss is not None:
            perplexity = results[f"reload/eval_perplexity_{name}"]
            lines.append(f"| {name} | {loss:.4g} | {perplexity:.4g} |")
    return "\n".join(lines)


def full_model_card(config, results, stats, run_url):
    base = config["model_name_or_path"]
    revision = config["model_revision"]
    world = config.get("world_size", 1)
    batch = (
        config["per_device_train_batch_size"]
        * config["gradient_accumulation_steps"]
        * world
    )
    return f"""---
base_model: {base}
base_model_relation: finetune
library_name: transformers
datasets:
- {mixture.DATASET}
pipeline_tag: text-generation
---

# {FULL_TITLE}

Full-parameter continued causal language model pretraining of [{base}](https://huggingface.co/{base}/tree/{revision})
(revision `{revision}`) on [{mixture.DATASET}](https://huggingface.co/datasets/{mixture.DATASET}/tree/{mixture.REVISION})
at revision `{mixture.REVISION}`.

**Training logs:** [Weights & Biases run]({run_url}). The run holds loss curves,
per-source losses, system metrics and the exact recipe YAML.

## Data mixture

Counts after tokenization with the base model's tokenizer, including the EOS that ends each row.
Instruction rows are rendered with the chat template.

{mixture_table(stats)}

## Training

- {config["num_train_epochs"]:g} epoch over {config["cutoff_len"]:,}-token packed blocks. Each token attends
  only to earlier tokens of its own row, and position ids restart at every row.
- Learning rate {config["learning_rate"]:g}, {config["lr_scheduler_type"]} schedule, warmup {config.get("warmup_steps", 0):g}
  of the steps. Effective batch {batch} blocks per optimizer step on {world} GPUs.
- BF16, DeepSpeed ZeRO-3, gradient checkpointing, seed {config["seed"]}.
- `training_config.json` lists the settings; `metrics.json` and `mixture_stats.json` hold the numbers.

## Results

Training loss {results["final/train_loss"]:.5g}. After reloading the saved model, validation loss
{results["reload/eval_loss"]:.5g} and perplexity {results["reload/eval_perplexity"]:.5g}.

{source_table(results, stats["train"])}

Validation uses the mixture's held-out split. It does not measure downstream chemistry performance.

## Inference

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

repo = "{config["repo_id"]}"
tokenizer = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo, dtype="auto", device_map="auto")
inputs = tokenizer("The molecular formula of water is", return_tensors="pt").to(model.device)
print(tokenizer.decode(model.generate(**inputs, max_new_tokens=32)[0], skip_special_tokens=True))
```
"""


def place(source, target, optional=False):
    """Hard-link or copy one release file after checking it."""
    if optional and not source.exists():
        return
    if source.is_symlink() or not source.is_file() or not source.stat().st_size:
        raise RuntimeError(f"Invalid release file: {source}")
    try:
        os.link(source, target)
    except OSError:
        shutil.copyfile(source, target)


def place_tokenizer(output, folder):
    for name in TOKENIZER_FILES:
        place(output / name, folder / name, optional=name in TOKENIZER_FILES[2:])


def upload(api, repo_id, folder, message):
    """Refuse leaked credentials, then upload to a public repository."""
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
        folder_path=str(folder),
        repo_type="model",
        commit_message=message,
    ).oid


def settings_for(config, repo_id):
    settings = {k: config[k] for k in PUBLIC_SETTINGS if k in config}
    settings.update(
        dataset=mixture.DATASET, dataset_revision=mixture.REVISION, repo_id=repo_id
    )
    return settings


def write_json(folder, name, value):
    (folder / name).write_text(json.dumps(value, indent=2, allow_nan=False))


def publish(api, repo_id, output, config, results):
    settings = settings_for(config, repo_id)
    with TemporaryDirectory() as directory:
        folder = Path(directory)
        for name in ("adapter_model.safetensors", "adapter_config.json"):
            place(output / name, folder / name)
        place_tokenizer(output, folder)
        write_json(folder, "training_config.json", settings)
        write_json(folder, "metrics.json", results)
        (folder / "README.md").write_text(model_card(settings, results))
        return upload(
            api, repo_id, folder, "Publish validated Qwen3-8B chemistry LoRA adapter"
        )


def publish_full(api, repo_id, output, config, results, stats, run_url):
    settings = settings_for(config, repo_id)
    weights = weight_files(output)
    if not any(name.endswith(".safetensors") for name in weights):
        raise RuntimeError(f"No safetensors weights in {output}")
    # Beside the output so the multi-gigabyte weights can be hard-linked.
    with TemporaryDirectory(dir=output.parent) as directory:
        folder = Path(directory)
        place(output / "config.json", folder / "config.json")
        place(
            output / "generation_config.json",
            folder / "generation_config.json",
            optional=True,
        )
        for name in weights:
            place(output / name, folder / name)
        place_tokenizer(output, folder)
        write_json(folder, "training_config.json", settings)
        write_json(folder, "metrics.json", results)
        write_json(folder, "mixture_stats.json", stats)
        (folder / "README.md").write_text(
            full_model_card(settings, results, stats, run_url)
        )
        return upload(api, repo_id, folder, f"Publish validated {FULL_TITLE}")
