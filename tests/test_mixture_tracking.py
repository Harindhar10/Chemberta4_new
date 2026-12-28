import json
import math
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from training import publish_adapter as hub
from training import run_mixture as launcher


def test_step_metrics():
    metrics = launcher.step_metrics(
        5, {"loss": 2, "learning_rate": 1e-4, "grad_norm": 3, "epoch": 0.2}
    )
    assert metrics == {
        "train/loss": 2,
        "train/learning_rate": 1e-4,
        "train/grad_norm": 3,
        "train/epoch": 0.2,
        "train/global_step": 5,
    }
    assert launcher.step_metrics(10, {"eval_loss": 1})["eval/perplexity"] == math.e


@pytest.fixture
def job(tmp_path, monkeypatch):
    cfg = launcher.full_recipe()
    monkeypatch.setattr(launcher.mixture, "ROOT", tmp_path)
    monkeypatch.setattr(launcher.mixture, "main", MagicMock())
    monkeypatch.setattr(launcher, "metadata", lambda c: c)
    output = tmp_path / cfg["output_dir"]
    wandb, api = MagicMock(), MagicMock()
    run = wandb.init.return_value.__enter__.return_value
    run.id, run.entity = "abc", "team"
    api.whoami.return_value = {"name": "chemist"}
    api.model_info.return_value.private = False

    def fake_train(config, tracker):
        for name in (
            "adapter_model.safetensors",
            "adapter_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "optimizer.pt",
            "private.env",
        ):
            (output / name).write_text("{}")
        (output / "train_results.json").write_text('{"train_loss": 2.1}')
        (output / "trainer_state.json").write_text(
            '{"global_step": 27, "max_steps": 27}'
        )
        (output / "eval_results.json").write_text(
            '{"eval_loss": 2, "eval_perplexity": 7.39}'
        )

    def local(config):
        path = launcher.write_recipe(config)
        (path.parent / "eval_results.json").write_text(
            '{"eval_loss": 2, "eval_perplexity": 7.39}'
        )

    monkeypatch.setattr(launcher, "train", MagicMock(side_effect=fake_train))
    monkeypatch.setattr(launcher, "local_run", MagicMock(side_effect=local))
    return cfg, output, api, hub.repository(api), wandb, run


def test_launch_and_retry(job):
    cfg, output, api, repo, wandb, run = job
    cfg["hf_token"] = "do-not-publish"
    assert cfg["eval_strategy"] == "steps" and cfg["eval_steps"] == 5
    assert cfg["logging_steps"] == 1
    assert repo == "chemist/qwen3-8b-chem-lora"
    api.upload_folder.side_effect = ConnectionError()
    with pytest.raises(ConnectionError):
        launcher.launch(cfg, False, api, repo, wandb)
    launcher.mixture.main.assert_called_once_with(("qwen3_8b_lora",))
    assert wandb.init.call_args.kwargs["project"] == "chemberta4-training"
    assert launcher.local_run.call_args_list[0].args[0]["max_steps"] == 2
    api.create_repo.assert_called_once_with(
        repo, repo_type="model", private=False, exist_ok=True
    )

    def check_release(folder_path, **kwargs):
        folder = Path(folder_path)
        assert {p.name for p in folder.iterdir()} == {
            "adapter_model.safetensors",
            "adapter_config.json",
            "tokenizer_config.json",
            "tokenizer.json",
            "README.md",
            "training_config.json",
            "metrics.json",
        }
        assert "do-not-publish" not in (folder / "training_config.json").read_text()
        assert (
            json.loads((folder / "metrics.json").read_text())["reload/eval_loss"] == 2
        )
        return MagicMock(oid="revision")

    api.upload_folder.side_effect = check_release
    launcher.launch(cfg, True, api, repo, wandb)
    wandb.init.assert_called_with(
        project="chemberta4-training",
        mode="online",
        entity="team",
        id="abc",
        resume="must",
        settings=wandb.Settings.return_value,
    )
    assert run.summary.update.call_args.args[0]["hf_commit"] == "revision"
    launcher.train.assert_called_once()
    assert launcher.local_run.call_count == 2
    (output / "adapter_model.safetensors").write_bytes(b"changed")
    with pytest.raises(RuntimeError, match="changed"):
        launcher.launch(cfg, True, api, repo, wandb)
    assert api.upload_folder.call_count == 2


def test_invalid_reload_blocks_upload(job):
    cfg, output, api, repo, wandb, _run = job
    original = launcher.local_run.side_effect

    def invalid(config):
        original(config)
        if not config["do_train"]:
            (output / "reload/eval_results.json").write_text(
                '{"eval_loss": NaN, "eval_perplexity": 1}'
            )

    launcher.local_run.side_effect = invalid
    with pytest.raises(RuntimeError, match="Non-finite"):
        launcher.launch(cfg, False, api, repo, wandb)
    assert not (output / "tracking.json").exists()
    api.create_repo.assert_not_called()


def test_credentials_block_upload(job, monkeypatch):
    cfg, output, api, repo, wandb, _run = job
    monkeypatch.setenv("HF_TOKEN", "fake-credential")
    original = launcher.train.side_effect

    def leaked(config, tracker):
        original(config, tracker)
        (output / "adapter_config.json").write_text('{"token":"fake-credential"}')

    launcher.train.side_effect = leaked
    with pytest.raises(RuntimeError, match="Credential"):
        launcher.launch(cfg, False, api, repo, wandb)
    api.create_repo.assert_not_called()


def test_private_repo_blocked(job):
    api = job[2]
    api.model_info.return_value.private = True
    with pytest.raises(RuntimeError, match="private"):
        hub.repository(api)


def test_trainer_callback(monkeypatch):
    import sys
    from types import SimpleNamespace

    def run_exp(args, callbacks):
        (reporter,) = callbacks
        state = SimpleNamespace(global_step=5, max_steps=27)
        args = SimpleNamespace(
            optim=SimpleNamespace(value="adamw_torch"),
            weight_decay=0,
            get_warmup_steps=lambda n: 0,
            max_grad_norm=1,
            train_batch_size=1,
            gradient_accumulation_steps=2,
        )
        reporter.on_train_begin(
            args,
            state,
            None,
            SimpleNamespace(get_nb_trainable_parameters=lambda: (2, 100)),
            SimpleNamespace(dataset=range(53)),
        )
        reporter.on_log(args, state, None, {"eval_loss": 1})

    monkeypatch.setitem(
        sys.modules, "llamafactory.train.tuner", SimpleNamespace(run_exp=run_exp)
    )
    monkeypatch.setitem(
        sys.modules, "transformers", SimpleNamespace(TrainerCallback=object)
    )
    monkeypatch.setattr(launcher, "isolate_documents", MagicMock())
    monkeypatch.setattr(launcher.mixture, "load_sources", lambda c: ["smiles"])
    monkeypatch.chdir(launcher.mixture.ROOT)
    sender = MagicMock()
    launcher.train_worker(launcher.full_recipe(), sender)
    launcher.isolate_documents.assert_called_once_with(["smiles"])
    params, metrics = [call.args[0][1] for call in sender.send.call_args_list]
    assert params["trainable_percent"] == 2 and params["effective_batch_size"] == 2
    assert metrics["eval/perplexity"] == math.e and metrics["train/global_step"] == 5
