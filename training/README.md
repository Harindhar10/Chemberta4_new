# Training

Run all LlamaFactory recipes from `training/`. Dataset and output paths are
relative to this directory. Each recipe has its own configuration and checkpoints.

## GPU setup

On a Linux CUDA host, start at the repository root and create a separate
environment for training.

```bash
cd training
python3.11 -m venv .venv
source .venv/bin/activate
```

If your host needs a specific CUDA build of PyTorch, install it before
LlamaFactory. Both Qwen recipes share this environment.

```bash
python -m pip install "llamafactory @ git+https://github.com/hiyouga/LlamaFactory.git@main" "transformers==5.8.0"
python -m pip check
python -c 'import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(); print(torch.cuda.get_device_name(0))'
```

## Recipes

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
