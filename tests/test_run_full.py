import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import yaml

from training import publish_adapter as hub
from training import run_full as full

STATS = {
    "train": {
        "smiles": {"rows": 3, "tokens": 30, "token_share": 75.0},
        "fineweb": {"rows": 1, "tokens": 10, "token_share": 25.0},
    },
    "validation": {"smiles": {"rows": 1, "tokens": 8, "token_share": 100.0}},
}
RUN_URL = "https://wandb.ai/team/chemberta4-training/runs/abc"
EVAL = {
    "eval_loss": 2,
    "eval_perplexity": 7.39,
    "eval_loss_smiles": 1.5,
    "eval_perplexity_smiles": 4.48,
}
WEIGHTS = (
    "model-00001-of-00002.safetensors",
    "model-00002-of-00002.safetensors",
    "model.safetensors.index.json",
)


def fake_run(path, gpus, env=None):
    config = yaml.safe_load(path.read_text())
    output = path.parent
    if config["do_train"]:
        steps = config.get("max_steps", 7)
        for name in (
            *WEIGHTS,
            "config.json",
            "generation_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "private.env",
        ):
            (output / name).write_text("{}")
        (output / "train_results.json").write_text('{"train_loss": 2.1}')
        (output / "trainer_state.json").write_text(
            json.dumps({"global_step": steps, "max_steps": steps})
        )
    (output / "eval_results.json").write_text(json.dumps(EVAL))


@pytest.fixture
def job(tmp_path, monkeypatch):
    cfg = full.full_recipe()
    monkeypatch.setattr(full.mixture, "ROOT", tmp_path)
    monkeypatch.setattr(full.mixture, "main", MagicMock())
    monkeypatch.setattr(full.mixture, "load_stats", lambda c: STATS)
    monkeypatch.setattr(full, "run_config", lambda c, g: {"world_size": g})
    monkeypatch.setattr(full, "run_recipe", MagicMock(side_effect=fake_run))
    wandb, api = MagicMock(), MagicMock()
    run = wandb.init.return_value.__enter__.return_value
    run.id, run.entity, run.url = "abc", "team", RUN_URL
    api.whoami.return_value = {"name": "chemist"}
    api.model_info.return_value.private = False
    return cfg, tmp_path / cfg["output_dir"], api, wandb, run


def calls(mock):
    return [
        (yaml.safe_load(c.args[0].read_text()), *c.args[1:]) for c in mock.call_args_list
    ]


def test_launch_publish_and_retry(job):
    cfg, output, api, wandb, run = job
    assert cfg["report_to"] == "wandb" and cfg["eval_steps"] == 1
    repo = hub.repository(api, hub.FULL_REPO)
    assert repo == "chemist/Qwen3-8B-Data-Mixture-1"

    def check_release(folder_path, **kwargs):
        folder = Path(folder_path)
        assert {p.name for p in folder.iterdir()} == {
            *WEIGHTS,
            "config.json",
            "generation_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "README.md",
            "training_config.json",
            "metrics.json",
            "mixture_stats.json",
        }
        card = (folder / "README.md").read_text()
        assert "# Qwen3-8B Data Mixture 1" in card
        assert f"[Weights & Biases run]({RUN_URL})" in card
        assert "| smiles | 3 | 30 | 75.00% | 1 | 8 |" in card
        assert "| fineweb | 1 | 10 | 25.00% | 0 | 0 |" in card
        assert "| smiles | 1.5 | 4.48 |" in card
        assert "on 4 GPUs" in card and "library_name: transformers" in card
        settings = json.loads((folder / "training_config.json").read_text())
        assert settings["world_size"] == 4 and settings["finetuning_type"] == "full"
        assert json.loads((folder / "mixture_stats.json").read_text()) == STATS
        return MagicMock(oid="revision")

    api.upload_folder.side_effect = check_release
    full.launch(cfg, False, api, repo, wandb, 4)

    full.mixture.main.assert_called_once_with(("qwen3_8b_full",))
    (smoke, smoke_gpus), (train, gpus, env), (reload, reload_gpus) = calls(
        full.run_recipe
    )
    assert smoke["max_steps"] == 2 and smoke["report_to"] == "none" and smoke_gpus == 4
    assert train == cfg and gpus == 4
    assert env == {
        "WANDB_PROJECT": "chemberta4-training",
        "WANDB_ENTITY": "team",
        "WANDB_RUN_ID": "abc",
        "WANDB_RESUME": "must",
    }
    assert reload_gpus == 1 and not reload["do_train"]
    assert "deepspeed" not in reload and "model_revision" not in reload
    assert reload["model_name_or_path"] == cfg["output_dir"]

    saved = [Path(c.args[0]).name for c in run.save.call_args_list]
    assert saved == ["recipe.yaml", "ds_z3.json"]
    wandb.Artifact.assert_called_once_with(name="qwen3-8b-full-recipe", type="config")
    run.log_artifact.assert_called_once_with(wandb.Artifact.return_value)
    first, second = wandb.init.call_args_list
    assert first.kwargs["resume"] == "never"
    assert second.kwargs["id"] == "abc" and second.kwargs["resume"] == "must"
    api.create_repo.assert_called_once_with(
        repo, repo_type="model", private=False, exist_ok=True
    )
    assert run.summary.update.call_args.args[0]["hf_commit"] == "revision"
    assert json.loads((output / "tracking.json").read_text())["world_size"] == 4

    full.launch(cfg, True, api, repo, wandb)
    assert full.run_recipe.call_count == 3 and api.upload_folder.call_count == 2
    (output / WEIGHTS[0]).write_bytes(b"changed")
    with pytest.raises(RuntimeError, match="changed"):
        full.launch(cfg, True, api, repo, wandb)
    with pytest.raises(SystemExit):
        full.launch(cfg, False, api, repo, wandb, 4)


def test_invalid_reload_blocks_upload(job):
    cfg, output, api, wandb, _run = job

    def invalid(path, gpus, env=None):
        fake_run(path, gpus, env)
        if path.parent.name == "reload":
            (path.parent / "eval_results.json").write_text(
                '{"eval_loss": NaN, "eval_perplexity": 1}'
            )

    full.run_recipe.side_effect = invalid
    with pytest.raises(RuntimeError, match="Non-finite"):
        full.launch(cfg, False, api, "chemist/x", wandb, 2)
    assert not (output / "tracking.json").exists()
    api.create_repo.assert_not_called()


def test_resume_waits_while_run_in_use(monkeypatch):
    sleeps = []
    monkeypatch.setattr(full.time, "sleep", sleeps.append)
    wandb = MagicMock()
    wandb.init.side_effect = [RuntimeError("run ID abc is in use"), "run"]
    tracking = {"id": "abc", "entity": "team"}
    assert full.resume_run(wandb, tracking, None, wait=5) == "run"
    assert sleeps == [5] and wandb.init.call_count == 2
    wandb.init.side_effect = RuntimeError("permission denied")
    with pytest.raises(RuntimeError, match="permission"):
        full.resume_run(wandb, tracking, None)
    wandb.init.side_effect = RuntimeError("in use")
    with pytest.raises(RuntimeError, match="in use"):
        full.resume_run(wandb, tracking, None, attempts=2, wait=0)


def test_run_recipe_commands(tmp_path, monkeypatch):
    run = MagicMock()
    monkeypatch.setattr(full.subprocess, "run", run)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,3")
    monkeypatch.setenv("WANDB_RUN_ID", "stale")
    path = tmp_path / "recipe.yaml"
    full.run_recipe(path, 4, {"WANDB_RUN_ID": "abc"})
    command = run.call_args.args[0]
    assert command[1:5] == ["-m", "torch.distributed.run", "--standalone", "--nproc_per_node=4"]
    assert command[-2:] == ["document_collator.py", str(path)]
    assert run.call_args.kwargs["cwd"] == full.mixture.ROOT
    assert run.call_args.kwargs["env"]["WANDB_RUN_ID"] == "abc"
    assert run.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"] == "2,3"
    full.run_recipe(path, 1)
    command, env = run.call_args.args[0], run.call_args.kwargs["env"]
    assert command[1:] == ["document_collator.py", str(path)]
    assert env["CUDA_VISIBLE_DEVICES"] == "2" and "WANDB_RUN_ID" not in env


def test_publish_full_refuses_credentials_and_missing_weights(tmp_path, monkeypatch):
    output = tmp_path / "model"
    output.mkdir()
    api = MagicMock()
    config = full.full_recipe()
    with pytest.raises(RuntimeError, match="No safetensors"):
        hub.publish_full(api, "chemist/x", output, config, {}, STATS, RUN_URL)
    for name in ("model.safetensors", "tokenizer.json", "tokenizer_config.json"):
        (output / name).write_text("{}")
    monkeypatch.setenv("HF_TOKEN", "fake-credential")
    (output / "config.json").write_text('{"token": "fake-credential"}')
    results = {
        "final/train_loss": 2.0,
        "reload/eval_loss": 2.0,
        "reload/eval_perplexity": 7.4,
    }
    with pytest.raises(RuntimeError, match="Credential"):
        hub.publish_full(api, "chemist/x", output, config, results, STATS, RUN_URL)
    api.create_repo.assert_not_called()
