"""Train, track, reload and publish the Qwen3-8B chemistry LoRA adapter."""

import argparse
import hashlib
import json
import math
import multiprocessing
import os
import subprocess
from datetime import UTC, datetime
from importlib.metadata import version

import yaml

if __package__:
    from . import prepare_mixture as mixture
    from .document_collator import isolate_documents
    from .publish_adapter import publish, repository
else:
    import prepare_mixture as mixture
    from document_collator import isolate_documents
    from publish_adapter import publish, repository

RECIPE = "qwen3_8b_lora"
PROJECT = "chemberta4-training"


ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")


def read_metrics(output, training=True, expected_steps=None, artifacts=ADAPTER_FILES):
    """Check a run's results and saved files; artifacts lists files that must be nonempty."""
    metrics = json.loads((output / "eval_results.json").read_text())
    keys = ["eval_loss", "eval_perplexity"]
    if training:
        metrics.update(json.loads((output / "train_results.json").read_text()))
        keys.append("train_loss")
        for filename in artifacts:
            if not (output / filename).stat().st_size:
                raise RuntimeError(f"Empty {output / filename}")
        state = json.loads((output / "trainer_state.json").read_text())
        if (
            state["global_step"] != (expected_steps or state["max_steps"])
            or state["global_step"] <= 0
        ):
            raise RuntimeError(f"Incomplete training in {output}")
    if not all(math.isfinite(metrics[key]) for key in keys):
        raise RuntimeError(f"Non-finite metrics in {output}")
    return {k: v for k, v in metrics.items() if isinstance(v, (float, int))}


def write_recipe(config):
    output = mixture.ROOT / config["output_dir"]
    output.mkdir(parents=True, exist_ok=False)
    path = output / "recipe.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    return path


def local_worker(config):
    os.chdir(mixture.ROOT)
    from llamafactory.train.tuner import run_exp

    isolate_documents(mixture.load_sources(config))
    run_exp(args=config)


def local_run(config):
    """Run untracked in a fresh process, with the same document masking."""
    path = write_recipe(config)
    worker = multiprocessing.get_context("spawn").Process(
        target=local_worker, args=(config,)
    )
    worker.start()
    worker.join()
    if worker.exitcode:
        raise RuntimeError(f"Local run exited with status {worker.exitcode}")
    if config["do_train"]:
        read_metrics(path.parent, expected_steps=config["max_steps"])


def train_worker(config, sender):
    """Stream Trainer events to the launcher, which owns the single W&B run."""
    os.chdir(mixture.ROOT)
    from llamafactory.train.tuner import run_exp
    from transformers import TrainerCallback

    isolate_documents(mixture.load_sources(config))

    class Reporter(TrainerCallback):
        def on_train_begin(
            self, args, state, control, model, train_dataloader, **kwargs
        ):
            trainable, total = model.get_nb_trainable_parameters()
            sender.send(
                (
                    "config",
                    {
                        "trainable_parameters": trainable,
                        "total_parameters": total,
                        "trainable_percent": 100 * trainable / total,
                        "optimizer": args.optim.value,
                        "weight_decay": args.weight_decay,
                        "warmup_steps": args.get_warmup_steps(state.max_steps),
                        "max_grad_norm": args.max_grad_norm,
                        "effective_batch_size": args.train_batch_size
                        * args.gradient_accumulation_steps,
                        "train_blocks": len(train_dataloader.dataset),
                        "max_steps": state.max_steps,
                    },
                )
            )

        def on_log(self, args, state, control, logs, **kwargs):
            sender.send(("metrics", step_metrics(state.global_step, logs)))

    with sender:
        run_exp(args=config, callbacks=[Reporter()])


def step_metrics(step, logs):
    values = {"train/global_step": step}
    for key, value in logs.items():
        if isinstance(value, (int, float)):
            name = (
                "eval/" + key[5:]
                if key.startswith("eval_")
                else "train/" + key.removeprefix("train_")
            )
            values[name] = value
    if "eval_loss" in logs:
        values["eval/perplexity"] = math.exp(logs["eval_loss"])
    return values


def train(config, run):
    ctx = multiprocessing.get_context("spawn")
    receiver, sender = ctx.Pipe(duplex=False)
    worker = ctx.Process(target=train_worker, args=(config, sender))
    worker.start()
    sender.close()
    try:
        with receiver:
            while True:
                try:
                    kind, values = receiver.recv()
                except EOFError:
                    break
                if kind == "config":
                    run.config.update(values)
                else:
                    run.log(values)
    except BaseException:
        worker.terminate()
        raise
    finally:
        worker.join()
    if worker.exitcode:
        raise RuntimeError(f"Training process exited with status {worker.exitcode}")


def metadata(config):
    git = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=mixture.ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    return {
        **config,
        "dataset_id": mixture.DATASET,
        "dataset_revision": mixture.REVISION,
        "attention": "document_isolated",
        "sources": mixture.load_sources(config),
        "source_rows": {name: size for name, size in mixture.SPLITS.values()},
        "git_commit": git.stdout.strip() or "unknown",
        "versions": {
            pkg: version(pkg)
            for pkg in (
                "torch",
                "transformers",
                "llamafactory",
                "peft",
                "datasets",
                "wandb",
                "huggingface_hub",
            )
        },
    }


def fingerprint(output):
    digest = hashlib.sha256()
    for name in (
        "adapter_model.safetensors",
        "adapter_config.json",
        "train_results.json",
        "eval_results.json",
        "reload/eval_results.json",
    ):
        with (output / name).open("rb") as stream:
            digest.update(hashlib.file_digest(stream, "sha256").digest())
    digest.update(mixture.DATASET.encode())
    digest.update(mixture.REVISION.encode())
    return digest.hexdigest()


def launch(config, retry, api, repo_id, wandb):
    output = mixture.ROOT / config["output_dir"]
    record = output / "tracking.json"
    if retry:
        tracking = json.loads(record.read_text())
        if (
            tracking["repo_id"] != repo_id
            or yaml.safe_load((output / "recipe.yaml").read_text()) != config
        ):
            raise RuntimeError("Repository or recipe differs from the original run.")
        if tracking["validated"] != fingerprint(output):
            raise RuntimeError("Validated adapter or results changed since reload.")
        options = {"id": tracking["id"], "entity": tracking["entity"], "resume": "must"}
    else:
        for path in (output, output.with_name(output.name + "_smoke")):
            if path.exists():
                raise SystemExit(
                    f"Move the existing run or change output_dir first: {path}"
                )
        mixture.main((RECIPE,))
        local_run(
            dict(
                config,
                max_steps=2,
                eval_strategy="no",
                output_dir=config["output_dir"] + "_smoke",
            )
        )
        stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
        options = {
            "name": f"qwen3-8b-lora-chem-mixture-{stamp}",
            "config": metadata(config),
            "resume": "never",
        }

    settings = wandb.Settings(
        x_stats_track_process_tree=True, x_stats_sampling_interval=5
    )
    with wandb.init(
        project=PROJECT, mode="online", settings=settings, **options
    ) as run:
        if not retry:
            write_recipe(config)
            tracking = {"id": run.id, "entity": run.entity, "repo_id": repo_id}
            run.define_metric("train/global_step")
            run.define_metric("*", step_metric="train/global_step", step_sync=True)
            train(config, run)
        metrics = read_metrics(output)
        if not retry:
            local_run(
                dict(
                    config,
                    do_train=False,
                    eval_strategy="no",
                    adapter_name_or_path=config["output_dir"],
                    output_dir=config["output_dir"] + "/reload",
                )
            )
        reload_metrics = read_metrics(output / "reload", training=False)
        if not retry:
            tracking["validated"] = fingerprint(output)
            record.write_text(json.dumps(tracking))
        results = {"final/" + k: v for k, v in metrics.items()}
        results.update({"reload/" + k: v for k, v in reload_metrics.items()})
        run.log(results)
        run.summary.update(results)
        commit = publish(api, repo_id, output, config, results)
        run.summary.update(
            {"hf_repo": f"https://huggingface.co/{repo_id}", "hf_commit": commit}
        )
        print(f"https://huggingface.co/{repo_id}/tree/{commit}", run.url, flush=True)


def full_recipe():
    return dict(
        mixture.recipe(RECIPE),
        eval_strategy="steps",
        eval_steps=5,
        # "non_padding" would sum the 4D float mask; one block per device has no padding.
        include_num_input_tokens_seen="all",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--publish-only",
        action="store_true",
        help="Retry a validated run without training",
    )
    args = parser.parse_args()
    for key in ("HF_TOKEN", "WANDB_API_KEY"):
        if not os.getenv(key):
            raise SystemExit(f"Set {key} before running.")
    import wandb
    from huggingface_hub import HfApi

    if not args.publish_only:
        import torch

        if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
            raise SystemExit("Select one BF16-capable GPU with CUDA_VISIBLE_DEVICES.")
    api = HfApi(token=os.environ["HF_TOKEN"])
    repo_id = repository(api)
    if not wandb.login(verify=True, prompt=False):
        raise SystemExit("W&B authentication failed.")
    launch(full_recipe(), args.publish_only, api, repo_id, wandb)


if __name__ == "__main__":
    main()
