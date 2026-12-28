"""Fully fine-tune Qwen3-8B on the chemistry mixture across GPUs with DeepSpeed
ZeRO-3, track it in W&B, reload and validate it, and publish it to the Hub."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from importlib.metadata import version
from importlib.util import find_spec

import yaml

if __package__:
    from . import prepare_mixture as mixture
    from .publish_adapter import FULL_REPO, publish_full, repository, weight_files
    from .run_mixture import PROJECT, metadata, read_metrics, write_recipe
else:
    import prepare_mixture as mixture
    from publish_adapter import FULL_REPO, publish_full, repository, weight_files
    from run_mixture import PROJECT, metadata, read_metrics, write_recipe

RECIPE = "qwen3_8b_full"
ARTIFACT = "qwen3-8b-full-recipe"
WANDB_ENV = ("WANDB_RUN_ID", "WANDB_RESUME", "WANDB_PROJECT", "WANDB_ENTITY")


def model_artifacts(output):
    return ["config.json", *weight_files(output)]


def run_recipe(path, gpus, env=None):
    """Train or evaluate one saved recipe: torchrun on several GPUs, else one process."""
    if gpus > 1:
        command = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc_per_node={gpus}",
            "document_collator.py",
            str(path),
        ]
    else:
        command = [sys.executable, "document_collator.py", str(path)]
    # Only the tracked training run may attach to the W&B run.
    environment = {k: v for k, v in os.environ.items() if k not in WANDB_ENV}
    if gpus == 1:
        first = os.getenv("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
        environment["CUDA_VISIBLE_DEVICES"] = first
    environment.update(env or {})
    subprocess.run(command, cwd=mixture.ROOT, env=environment, check=True)


def log_recipe(run, wandb, path, config):
    """Attach the exact recipe YAML and DeepSpeed config to the W&B run."""
    deepspeed = mixture.ROOT / config["deepspeed"]
    for file in (path, deepspeed):
        run.save(str(file), base_path=str(file.parent), policy="now")
    artifact = wandb.Artifact(name=ARTIFACT, type="config")
    artifact.add_file(str(path), name="recipe.yaml")
    artifact.add_file(str(deepspeed), name=deepspeed.name)
    run.log_artifact(artifact)


def reload_recipe(config):
    """Evaluate the saved model on one GPU, without DeepSpeed or tracking."""
    reload = {k: v for k, v in config.items() if k not in ("deepspeed", "model_revision")}
    return dict(
        reload,
        model_name_or_path=config["output_dir"],
        do_train=False,
        eval_strategy="no",
        report_to="none",
        output_dir=config["output_dir"] + "/reload",
    )


def fingerprint(output):
    digest = hashlib.sha256()
    for name in (
        *model_artifacts(output),
        "train_results.json",
        "eval_results.json",
        "reload/eval_results.json",
    ):
        with (output / name).open("rb") as stream:
            digest.update(hashlib.file_digest(stream, "sha256").digest())
    digest.update(mixture.DATASET.encode())
    digest.update(mixture.REVISION.encode())
    return digest.hexdigest()


def run_config(config, gpus):
    values = metadata(config)
    values["versions"]["deepspeed"] = version("deepspeed")
    values.update(world_size=gpus, mixture=mixture.load_stats(config))
    return values


def resume_run(wandb, tracking, settings, attempts=10, wait=30):
    """Resume the tracked run, waiting while W&B still holds it for the last writer.

    Right after the training ranks exit, the server can refuse the resume with
    "run ID ... is in use" until it has processed their finish.
    """
    for attempt in range(attempts):
        try:
            return wandb.init(
                project=PROJECT,
                mode="online",
                id=tracking["id"],
                entity=tracking["entity"],
                resume="must",
                settings=settings,
            )
        except Exception as error:
            if "in use" not in str(error) or attempt == attempts - 1:
                raise
            print(f"W&B run still in use; retrying in {wait}s", flush=True)
            time.sleep(wait)


def launch(config, retry, api, repo_id, wandb, gpus=None):
    output = mixture.ROOT / config["output_dir"]
    record = output / "tracking.json"
    settings = wandb.Settings(
        x_stats_track_process_tree=True, x_stats_sampling_interval=5
    )
    if retry:
        tracking = json.loads(record.read_text())
        if (
            tracking["repo_id"] != repo_id
            or yaml.safe_load((output / "recipe.yaml").read_text()) != config
        ):
            raise RuntimeError("Repository or recipe differs from the original run.")
        if tracking["validated"] != fingerprint(output):
            raise RuntimeError("Validated model or results changed since reload.")
    else:
        smoke_output = output.with_name(output.name + "_smoke")
        for path in (output, smoke_output):
            if path.exists():
                raise SystemExit(
                    f"Move the existing run or change output_dir first: {path}"
                )
        mixture.main((RECIPE,))
        smoke = dict(
            config,
            max_steps=2,
            eval_strategy="no",
            report_to="none",
            output_dir=config["output_dir"] + "_smoke",
        )
        run_recipe(write_recipe(smoke), gpus)
        read_metrics(
            smoke_output, expected_steps=2, artifacts=model_artifacts(smoke_output)
        )

        stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
        # Create the run and attach the recipe, then close it: the training
        # ranks resume it, since one W&B run takes one writer at a time.
        with wandb.init(
            project=PROJECT,
            mode="online",
            name=f"qwen3-8b-full-chem-mixture-{stamp}",
            config=run_config(config, gpus),
            resume="never",
            settings=settings,
        ) as run:
            path = write_recipe(config)
            log_recipe(run, wandb, path, config)
            tracking = {
                "id": run.id,
                "entity": run.entity,
                "repo_id": repo_id,
                "world_size": gpus,
            }
        run_recipe(
            path,
            gpus,
            {
                "WANDB_PROJECT": PROJECT,
                "WANDB_ENTITY": tracking["entity"],
                "WANDB_RUN_ID": tracking["id"],
                "WANDB_RESUME": "must",
            },
        )
        read_metrics(output, artifacts=model_artifacts(output))
        run_recipe(write_recipe(reload_recipe(config)), 1)
        read_metrics(output / "reload", training=False)
        tracking["validated"] = fingerprint(output)
        record.write_text(json.dumps(tracking))

    metrics = read_metrics(output, artifacts=model_artifacts(output))
    reload_metrics = read_metrics(output / "reload", training=False)
    with resume_run(wandb, tracking, settings) as run:
        results = {"final/" + k: v for k, v in metrics.items()}
        results.update({"reload/" + k: v for k, v in reload_metrics.items()})
        run.log(results)
        run.summary.update(results)
        commit = publish_full(
            api,
            repo_id,
            output,
            dict(config, world_size=tracking["world_size"]),
            results,
            mixture.load_stats(config),
            run.url,
        )
        run.summary.update(
            {"hf_repo": f"https://huggingface.co/{repo_id}", "hf_commit": commit}
        )
        print(f"https://huggingface.co/{repo_id}/tree/{commit}", run.url, flush=True)


def full_recipe():
    return dict(
        mixture.recipe(RECIPE),
        # A full epoch is only a few optimizer steps, so evaluate after each one.
        eval_strategy="steps",
        eval_steps=1,
        # "non_padding" would sum the 4D float mask; one block per device has no padding.
        include_num_input_tokens_seen="all",
        report_to="wandb",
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

    gpus = None
    if not args.publish_only:
        import torch

        gpus = torch.cuda.device_count()
        if gpus < 2 or not torch.cuda.is_bf16_supported():
            raise SystemExit(
                "Select two or more BF16-capable GPUs with CUDA_VISIBLE_DEVICES."
            )
        if find_spec("deepspeed") is None:
            raise SystemExit("Install deepspeed in the training environment.")
    api = HfApi(token=os.environ["HF_TOKEN"])
    repo_id = repository(api, FULL_REPO)
    if not wandb.login(verify=True, prompt=False):
        raise SystemExit("W&B authentication failed.")
    launch(full_recipe(), args.publish_only, api, repo_id, wandb, gpus)


if __name__ == "__main__":
    main()
