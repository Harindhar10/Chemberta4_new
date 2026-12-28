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
    "wandb==0.31.0" \
    deepspeed \
    huggingface_hub \
    jinja2 \
    pyyaml

uv pip check --python /venv/chemberta-training/bin/python

source /venv/chemberta-training/bin/activate
cd training
python -c 'import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(); print(torch.cuda.get_device_name(0))'
```

## Chemistry mixture continued pretraining

The launcher trains **Qwen3-8B only**. Supply a Hugging Face token with
permission to create and write model repositories in `HF_TOKEN` and your
Weights & Biases key in `WANDB_API_KEY` via the host's secret manager or shell.
The launcher publishes the validated adapter **publicly** to
`<HF username>/qwen3-8b-chem-lora`. Later runs update the same public repository.
An existing private repository with that name stops the run.

```bash
CUDA_VISIBLE_DEVICES=0 python run_mixture.py
```

The launcher prepares the 8B dataset and runs a local two-step smoke test.
Full training uses one epoch, LoRA rank 8, a constant 1e-4 learning rate
and two sequences per optimizer update. One online W&B run in
`chemberta4-training` records the recipe, package and data revisions, parameter
counts, system metrics sampled every five seconds across the process tree, training metrics every
step, and validation loss and perplexity every five steps and at completion.
The launcher streams Trainer callbacks to W&B, so the standalone YAML keeps
`report_to: none` to avoid duplicate reporting.

The adapter is reloaded in a fresh process and evaluated before publication.
The W&B summary includes reload results, the Hub URL and the commit ID.
Only the adapter, tokenizer, model card, selected settings and numeric
results are uploaded. Checkpoints and optimizer state stay local.

If publication fails after validation, keep the output directory intact and
run `python run_mixture.py --publish-only` with the same accounts to recheck
the files, resume the same W&B run and retry upload without a GPU.

The [mixture](https://huggingface.co/datasets/sauravroy34/chem_mixture_tokens_100000)
is pinned in `prepare_mixture.py`. Each `pretrain.yaml` pins its model and
tokenizer. Preparation shuffles only the 1,554 training rows with seed 42
and maps the 188 `valid` rows to `validation`. It renders instruction JSON
with the model's chat template and preserves the other sources as plain
text. All tokens participate in causal language modeling, including user
messages. EOS ends each row. Packing keeps the final partial block.
Each token attends only to earlier tokens of its own row, never to other rows
packed into the same block. `pack()` records row indices and per-row positions,
and `document_collator.py` turns them into a block-diagonal causal mask with
SDPA attention. The first token of each row has no training target. A row
split across two blocks loses its earlier part in the second block. Losses are
not comparable with runs that attended across rows.

Training and validation loss are also logged for each mixture source, as
`train/loss_<source>`, `eval/loss_<source>` and `eval/perplexity_<source>`. They
also appear in `eval_results.json`. Each value is the mean over that source's
predicted tokens since the last log. Preparation writes the source names to
`sources.json` beside the tokenized splits and prints each source's token count.
Per-step training curves are noisy: one update sees only two blocks, so a rare
source can be missing from a step. Compare the validation curves instead.
Both models produce 53 training and 10 validation blocks at 2,048 tokens.
Validation measures loss on the same source mixture and cannot establish
downstream chemistry performance.

For standalone local training without tracking or publication, use the commands from
`training/`. Run preparation before using the YAML directly. The split
names in the recipes refer to the saved DatasetDict under `data/tokenized/`.

```bash
python -c 'import prepare_mixture as m; m.main(("qwen3_8b_lora",))'
CUDA_VISIBLE_DEVICES=0 python document_collator.py qwen3_8b_lora/pretrain.yaml
```

Do not use `llamafactory-cli train` with these recipes: its pretraining
collator reads the row indices as plain ones and lets rows attend to each other.
The collator refuses flash-attn and models with non-full attention layers, such
as hybrid linear-attention models, because those would ignore the mask.

The launcher requires fresh output paths. It writes smoke tests under
`outputs/<recipe>/chem_mixture_smoke/` and full runs under
`outputs/<recipe>/chem_mixture/`. Look for `adapter_model.safetensors`,
`adapter_config.json`, `train_results.json`, `eval_results.json` and
`reload/eval_results.json`. Keep the corresponding base weights to use
each adapter. Archive previous runs or change `output_dir` before repeating.

## Full fine-tuning (multi-GPU)

`run_full.py` updates every weight of Qwen3-8B on the same mixture. It uses the
same row isolation and per-source losses as the LoRA run. AdamW needs about 130 GB
for the weights, gradients and optimizer state. DeepSpeed ZeRO-3
([`qwen3_8b_full/ds_z3.json`](qwen3_8b_full/ds_z3.json)) shards all three across
the GPUs, and each GPU trains on different blocks. Use at least two BF16 GPUs; 4–8
GPUs with 80 GB each are recommended. The install command above includes `deepspeed`.
Allow about 40 GB of disk: the smoke test and the full run each save a 16 GB BF16 model.

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python run_full.py
# If only the upload failed:
CUDA_VISIBLE_DEVICES=0,1,2,3 python run_full.py --publish-only
```

The launcher prepares `data/tokenized/qwen3_8b_full`. That directory also holds
`mixture_stats.json` with rows, tokens and token share for each source and split.
The launcher then runs a two-step smoke test and the full epoch under `torchrun`.
The recipe in [`qwen3_8b_full/pretrain.yaml`](qwen3_8b_full/pretrain.yaml) uses
learning rate 1e-5, a cosine schedule, 10% warmup and one block per GPU per step.

All logs go to one W&B run in `chemberta4-training`: train and eval loss after every step, per-source curves,
system metrics, and the run's exact `recipe.yaml` and `ds_z3.json`. The two files appear under Files and as the
`qwen3-8b-full-recipe` config artifact.

The saved model is reloaded and evaluated on one GPU. It is then published **publicly** to
`<HF username>/Qwen3-8B-Data-Mixture-1`, with the config, safetensors weights and tokenizer. The model
card, titled *Qwen3-8B Data Mixture 1*, includes the mixture table, results by source and a link to the
W&B run. An existing private repository with that name stops the run. Outputs are written to
`outputs/qwen3_8b_full/chem_mixture/`, the smoke test to `chem_mixture_smoke/`. Optimizer checkpoints
are not saved.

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
