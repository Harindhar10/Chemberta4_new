# Training

Run all LlamaFactory recipes from `training/`. Dataset and output paths are
relative to this directory. Each recipe has its own configuration and checkpoints.

## GPU setup

Use a Linux CUDA host with Python 3.11 or newer and `uv` installed.
From the repository root, create a separate environment for both Qwen recipes.

```sh
python3 -m venv /venv/chemberta-training

uv pip install --python /venv/chemberta-training/bin/python --upgrade pip
```

If your host needs a specific CUDA build of PyTorch, install it in
`/venv/chemberta-training` before installing LlamaFactory.

```sh
uv pip install --python /venv/chemberta-training/bin/python \
    "llamafactory @ git+https://github.com/hiyouga/LlamaFactory.git@6f0ec85c4aca070985c00aaf9f4984f6d84bc759" \
    "transformers==5.8.0" \
    "datasets==4.0.0" \
    jinja2 \
    pyyaml

uv pip check --python /venv/chemberta-training/bin/python

source /venv/chemberta-training/bin/activate
cd training
python -c 'import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(); print(torch.cuda.get_device_name(0))'
```

## Chemistry mixture continued pretraining

After GPU setup, select one BF16 CUDA GPU. Plan for 80 GB for the larger
model and enough disk for both base models, checkpoints and adapters.

```bash
CUDA_VISIBLE_DEVICES=0 python run_mixture.py
```

The launcher prepares both datasets, runs a two-step smoke test for each
model, then trains the 8B and 27B adapters sequentially from their respective
base weights. Each full run uses one epoch, LoRA rank 8, a constant 1e-4
learning rate and two sequences per optimizer update. Vision components
remain frozen on the 27B model. Each run evaluates on the supplied validation
split. The launcher reloads each full adapter in a fresh process for another
validation pass and stops on missing artifacts or non-finite metrics.

The [mixture](https://huggingface.co/datasets/sauravroy34/chem_mixture_tokens_100000)
is pinned in `prepare_mixture.py`. Each `pretrain.yaml` pins its model and
tokenizer. Preparation shuffles only the 1,554 training rows with seed 42
and maps the 188 `valid` rows to `validation`. It renders instruction JSON
with the model's chat template and preserves the other sources as plain
text. All tokens participate in causal language modeling, including user
messages. EOS separates documents. Packing keeps the final partial block.
Both models produce 53 training and 10 validation blocks at 2,048 tokens.
Validation measures loss on the same source mixture and cannot establish
downstream chemistry performance.

To prepare data alone or rerun one model, use the following commands from
`training/`. Run preparation before using either YAML directly. The split
names in the recipes refer to the saved DatasetDict under `data/tokenized/`.

```bash
python prepare_mixture.py
CUDA_VISIBLE_DEVICES=0 llamafactory-cli train qwen3_8b_lora/pretrain.yaml
CUDA_VISIBLE_DEVICES=0 llamafactory-cli train qwen38_27b_lora/pretrain.yaml
```

The launcher requires fresh output paths. It writes smoke tests under
`outputs/<recipe>/chem_mixture_smoke/` and full runs under
`outputs/<recipe>/chem_mixture/`. Look for `adapter_model.safetensors`,
`adapter_config.json`, `train_results.json`, `eval_results.json` and
`reload/eval_results.json`. Keep the corresponding base weights to use
each adapter. Archive previous runs or change `output_dir` before repeating.

## Supervised fine-tuning demos

| Recipe | Task | GPU guidance |
| --- | --- | --- |
| [Qwen3-8B LoRA](qwen3_8b_lora/README.md) | Text-only supervised fine-tuning | ~16 GB for BF16 weights alone, plus training overhead |
| [Qwen3.8-27B LoRA](qwen38_27b_lora/README.md) | Text-only supervised fine-tuning | Plan for 80 GB with BF16 |

With the environment active, choose one command for the two-step demo.

```bash
CUDA_VISIBLE_DEVICES=0 llamafactory-cli train qwen3_8b_lora/train.yaml
# Or run the larger model
CUDA_VISIBLE_DEVICES=0 llamafactory-cli train qwen38_27b_lora/train.yaml
```

See the linked recipe guides for expected artifacts and longer runs.

## Datasets

The shared `chemistry_demo` entry in [dataset_info.json](data/dataset_info.json)
points to [four demo examples](data/chemistry.json). Use them to check the
training pipeline. Keep evaluation examples separate from training data.

To add a dataset, save a new JSON array in `data/` with `instruction`, `input`
and `output` fields. Use an empty string for unused input. Copy the demo
registry entry under a new name, update `file_name`, and select that name
with `dataset` in the recipe YAML. Keep `dataset_dir: data`.

## Add a model

1. Create `<model>_<method>/` with a `train.yaml` and a short README.
2. Set the model ID, prompt template, tuning targets and memory settings.
   Review model-specific options such as thinking and vision freezing before
   reusing the Qwen configuration.
3. Use `outputs/<model>_<method>/smoke` for the demo and a fresh output
   directory for each longer run.
4. Document hardware requirements, dependency changes and expected artifacts.
   Add the recipe to the table above.
