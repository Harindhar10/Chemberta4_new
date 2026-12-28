import math
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("llamafactory")

from training import document_collator as dc  # noqa: E402


def test_mask_labels_and_padding():
    collate = dc.DocumentCollator(pad_token_id=9, dtype=torch.float32)
    batch = collate(
        [
            # Row 1 is "5 6 EOS", row 2 starts at index 3.
            {
                "input_ids": [5, 6, 0, 7, 8],
                "attention_mask": [1, 1, 1, 2, 2],
                "position_ids": [0, 1, 2, 0, 1],
                "source_ids": [0, 0, 0, 1, 1],
            },
            {
                "input_ids": [4, 3],
                "attention_mask": [1, 1],
                "position_ids": [0, 1],
                "source_ids": [1, 1],
            },
        ]
    )
    assert batch["source_ids"].tolist() == [[0, 0, 0, 1, 1], [1, 1, -1, -1, -1]]
    assert batch["input_ids"].tolist() == [[5, 6, 0, 7, 8], [4, 3, 9, 9, 9]]
    assert batch["position_ids"].tolist() == [[0, 1, 2, 0, 1], [0, 1, 0, 0, 0]]
    assert batch["labels"].tolist() == [
        [5, 6, 0, -100, 8],
        [4, 3, -100, -100, -100],
    ]
    allowed = (batch["attention_mask"] == 0).squeeze(1).tolist()
    o, x = True, False
    assert allowed[0] == [
        [o, x, x, x, x],
        [o, o, x, x, x],
        [o, o, o, x, x],
        [x, x, x, o, x],
        [x, x, x, o, o],
    ]
    assert allowed[1][:2] == [[o, x, x, x, x], [o, o, x, x, x]]


class Base:
    """Stands in for LlamaFactory's CustomTrainer."""

    def __init__(self, logits):
        self.logits = logits
        self.logged = []

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        assert "source_ids" not in inputs and return_outputs
        return torch.tensor(0.5), {"logits": self.logits}

    def log(self, logs, *args, **kwargs):
        self.logged.append(dict(logs))


def token_losses(logits, labels):
    return torch.nn.functional.cross_entropy(
        logits[0, :-1], labels[0, 1:], reduction="none"
    ).tolist()


def test_source_losses():
    torch.manual_seed(0)
    logits = torch.randn(1, 5, 4)
    labels = torch.tensor([[1, 2, 3, -100, 0]])
    trainer = dc.source_loss_trainer(Base, ["a", "b", "c"])(logits)
    model = SimpleNamespace(training=True)

    def inputs():
        return {"labels": labels, "source_ids": torch.tensor([[0, 0, 0, 1, 1]])}

    assert trainer.compute_loss(model, inputs()).item() == 0.5
    # Targets 2 and 3 are source a; target 0 is source b; -100 is skipped.
    first, second, _, last = token_losses(logits, labels)
    trainer.log({"loss": 0.5})
    logs = trainer.logged.pop()
    assert logs["loss_a"] == pytest.approx((first + second) / 2)
    assert logs["loss_b"] == pytest.approx(last)
    assert "loss_c" not in logs
    trainer.log({"loss": 0.5})
    assert trainer.logged.pop() == {"loss": 0.5}

    model.training = False
    loss, outputs = trainer.compute_loss(model, inputs(), return_outputs=True)
    assert outputs["logits"] is logits
    trainer.log({"loss": 0.1})
    assert trainer.logged.pop() == {"loss": 0.1}
    metrics = {"eval_loss": 0.5}
    trainer.log(metrics)
    assert metrics["eval_loss_b"] == pytest.approx(last)
    assert metrics["eval_perplexity_b"] == pytest.approx(math.exp(last))
    assert trainer.logged.pop() == metrics


def test_source_losses_span_chunks(monkeypatch):
    monkeypatch.setattr(dc, "CHUNK", 2)
    torch.manual_seed(1)
    logits = torch.randn(1, 6, 3)
    labels = torch.tensor([[0, 1, 2, 0, 1, 2]])
    totals = dc.SourceTotals(["a"])
    totals.add(logits, labels, torch.zeros_like(labels))
    expected = sum(token_losses(logits, labels)) / 5
    assert totals.pop() == {"a": pytest.approx(expected)}
    assert totals.pop() == {}


def test_source_losses_sum_across_ranks(monkeypatch):
    import torch.distributed as dist

    reduced = []

    def all_reduce(tensor):
        # Pretend a second rank holds identical totals.
        reduced.append(tensor.dtype)
        tensor.mul_(2)

    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "all_reduce", all_reduce)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    totals = dc.SourceTotals(["a", "b"])
    logits = torch.randn(1, 3, 4)
    labels = torch.tensor([[1, 2, 3]])
    totals.add(logits, labels, torch.tensor([[0, 0, 0]]))
    # The mean is unchanged when sums and counts both double.
    assert totals.pop() == {"a": pytest.approx(sum(token_losses(logits, labels)) / 2)}
    assert reduced == [torch.float64, torch.long]
    # A rank that saw no tokens still joins both reductions.
    assert totals.pop() == {}
    assert len(reduced) == 4


def config(**values):
    return SimpleNamespace(_attn_implementation="sdpa", **values)


def test_check_accepts_full_attention():
    dc.check(config(layer_types=["full_attention"] * 4))
    dc.check(config(text_config=SimpleNamespace(layer_types=["full_attention"])))
    dc.check(config())


@pytest.mark.parametrize(
    "bad",
    [
        dict(_attn_implementation="flash_attention_2"),
        dict(layer_types=["full_attention", "linear_attention"]),
        dict(text_config=SimpleNamespace(layer_types=["sliding_attention"])),
    ],
)
def test_check_refuses_unisolated_models(bad):
    with pytest.raises(ValueError):
        dc.check(SimpleNamespace(**{**vars(config()), **bad}))


def test_isolate_documents_patches_workflow(monkeypatch):
    model = SimpleNamespace(config=config(), dtype=torch.bfloat16)
    workflow = SimpleNamespace(
        load_model=lambda *a, **k: model,
        DataCollatorForLanguageModeling=None,
        CustomTrainer=Base,
    )
    from llamafactory.train import pt

    monkeypatch.setattr(pt, "workflow", workflow)
    dc.isolate_documents(["a"])
    assert issubclass(workflow.CustomTrainer, Base)
    tokenizer = SimpleNamespace(pad_token_id=3)
    with pytest.raises(RuntimeError):
        workflow.DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
    assert workflow.load_model() is model
    collate = workflow.DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
    assert collate == dc.DocumentCollator(3, torch.bfloat16)
