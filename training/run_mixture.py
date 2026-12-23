"""Prepare, smoke-test, train and reload both LoRA adapters on one CUDA GPU."""

import json
import math
import subprocess

import prepare_mixture as mixture
import yaml


def run(config):
    output = mixture.ROOT / config["output_dir"]
    output.mkdir(parents=True, exist_ok=False)
    path = output / "recipe.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    subprocess.run(
        ["llamafactory-cli", "train", str(path)], cwd=mixture.ROOT, check=True
    )
    metrics = json.loads((output / "eval_results.json").read_text())
    keys = ["eval_loss", "eval_perplexity"]
    if config["do_train"]:
        metrics.update(json.loads((output / "train_results.json").read_text()))
        keys.append("train_loss")
        for filename in ("adapter_config.json", "adapter_model.safetensors"):
            if not (output / filename).stat().st_size:
                raise RuntimeError(f"Empty {output / filename}")
        if config.get("max_steps") == 2:
            state = json.loads((output / "trainer_state.json").read_text())
            if state["global_step"] != 2:
                raise RuntimeError(f"Incomplete smoke test in {output}")
    if not all(math.isfinite(metrics[key]) for key in keys):
        raise RuntimeError(f"Non-finite metrics in {output}")
    print(output, {key: metrics[key] for key in keys}, flush=True)


def main():
    import torch

    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise SystemExit("Select one BF16-capable GPU with CUDA_VISIBLE_DEVICES.")
    configs = [mixture.recipe(name) for name in mixture.RECIPES]
    for config in configs:
        for suffix in ("", "_smoke"):
            path = mixture.ROOT / (config["output_dir"] + suffix)
            if path.exists():
                raise SystemExit(
                    f"Move the existing run or change output_dir first: {path}"
                )
    mixture.main()
    for config in configs:
        run(dict(config, max_steps=2, output_dir=config["output_dir"] + "_smoke"))
    for config in configs:
        run(config)
        run(
            dict(
                config,
                do_train=False,
                adapter_name_or_path=config["output_dir"],
                output_dir=config["output_dir"] + "/reload",
            )
        )


if __name__ == "__main__":
    main()
