# Qwen3.8-27B LoRA trial

For the chemistry mixture, use [continued pretraining](../README.md#chemistry-mixture-continued-pretraining) with `pretrain.yaml`. The commands below run the supervised demo.

Follow the [shared setup](../README.md) and run from `training/` on a BF16-capable GPU.
Plan for an 80 GB GPU. The base weights alone occupy roughly 54 GB in BF16.
Actual peak memory depends on the training stack. This example uses ordinary LoRA
with frozen vision components and text-only supervised fine-tuning.

## Run the smoke test

```bash
CUDA_VISIBLE_DEVICES=0 llamafactory-cli train qwen38_27b_lora/train.yaml
```

The first run downloads the model from Hugging Face. Choose an available GPU
by changing the device index. Check for two finite loss values and look for
`adapter_config.json` and `adapter_model.safetensors` under
`outputs/qwen38_27b_lora/smoke/`.
Keep the base model available to load the adapter later.

## Train on your own data

Register your dataset using the [shared data instructions](../README.md#datasets)
and set `dataset` in `train.yaml` to its registered name.
The four demo rows exercise two optimizer steps at an effective batch size
of two on one GPU. They are too few to assess model quality.

For a longer run, remove `max_steps`, set `num_train_epochs: 1.0`, choose a
fresh `output_dir`, and increase `save_steps` to suit the dataset size.
Adjust `cutoff_len` if prompts and answers exceed 512 tokens. Record the
installed Git revision with `python -m pip freeze` for reproducibility.

[Model card](https://huggingface.co/Qwen/Qwen3.8-27B) ·
[LlamaFactory model guide](https://github.com/hiyouga/LlamaFactory/blob/main/.agents/skills/llamafactory-qwen38-sft/SKILL.md)
