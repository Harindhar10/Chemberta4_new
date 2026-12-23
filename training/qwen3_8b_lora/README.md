# Qwen3-8B LoRA

For the chemistry mixture, use [continued pretraining](../README.md#chemistry-mixture-continued-pretraining) with `pretrain.yaml`. The commands below run the supervised demo.

This recipe fine-tunes [Qwen/Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B)
with the [LlamaFactory Qwen3 template](https://github.com/hiyouga/LlamaFactory/blob/main/src/llamafactory/data/template.py).
Thinking is disabled because the shared chemistry examples contain only final answers.

Follow the [GPU setup](../README.md#gpu-setup) and run from `training/`.
The unquantized BF16 weights alone need roughly 16 GB. Allow extra memory
for activations, adapters and optimizer state.

```bash
CUDA_VISIBLE_DEVICES=0 llamafactory-cli train qwen3_8b_lora/train.yaml
```

On one GPU the four examples yield two optimizer steps. Check for two finite
loss values and both `adapter_config.json` and `adapter_model.safetensors`
in `outputs/qwen3_8b_lora/smoke/`.

For a longer run, [register your dataset](../README.md#datasets), set
`dataset` to its name, replace `max_steps` with `num_train_epochs: 1.0`,
and choose a fresh `output_dir`. Adjust `save_steps` and `cutoff_len` for your data.
