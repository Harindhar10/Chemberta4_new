"""Tests for the IFEval / IFBench glue.

Scoring is IFBench's own ``run_eval.py``, so these tests pin only our side:
the files we hand it, the averaging of what it writes, and the
checkpoint/resume loop. The scorer itself runs in the last test, only when
``$IFBENCH_DIR`` points at a checkout with the ``ifeval`` extra installed.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from chemberta4.evaluation.backends.base import ModelBackend, Response
from chemberta4.evaluation.runner import generate, load_jsonl, pending
from chemberta4.tasks.instruction_following import data, run

ROWS = [
    {"key": 1, "prompt": "Write a haiku. Do not use any commas.",
     "instruction_id_list": ["punctuation:no_comma"], "kwargs": [{}]},
    {"key": 2, "prompt": "Describe water in all lowercase letters.",
     "instruction_id_list": ["change_case:english_lowercase"], "kwargs": [{}]},
    {"key": 3, "prompt": "Answer in lowercase and with no commas: what is ice?",
     "instruction_id_list": ["change_case:english_lowercase", "punctuation:no_comma"],
     "kwargs": [{}, {}]},
]
ANSWERS = {
    ROWS[0]["prompt"]: "quiet pond at dusk\nfrog leaps in\nsplash of silver",  # follows
    ROWS[1]["prompt"]: "Water is wet.",  # not lowercase
    ROWS[2]["prompt"]: "ice is frozen water, cold and hard",  # lowercase, has a comma
}


@pytest.fixture
def rows(monkeypatch):
    monkeypatch.setattr(data, "load", lambda benchmark: [dict(r) for r in ROWS])
    return ROWS


class FakeBackend(ModelBackend):
    model = "fake/if"

    def __init__(self, fail: set[str] = frozenset()) -> None:
        self.fail = fail

    def generate(self, messages, **overrides) -> Response:
        prompt = messages[-1]["content"]
        if prompt in self.fail:
            return Response(text="boom", status=502)
        return Response(text=ANSWERS[prompt])


def fake_scorer(prompts: Path, responses: Path, eval_dir: Path) -> None:
    """Stand-in for run_eval: writes its output format from hand-made judgements."""
    judged = {
        1: [True],
        2: [False],
        3: [True, False],
    }
    for mode in ("strict", "loose"):
        with open(eval_dir / f"ifeval-eval_results_{mode}.jsonl", "w") as f:
            for row in load_jsonl(prompts):
                follow = judged[row["key"]]
                f.write(json.dumps({
                    "instruction_id_list": row["instruction_id_list"],
                    "prompt": row["prompt"], "response": "",
                    "follow_all_instructions": all(follow),
                    "follow_instruction_list": follow,
                }) + "\n")


def test_requests_are_a_single_user_turn_and_respect_limit(rows) -> None:
    requests = run.build_requests("ifeval", limit=2)
    assert [r.key for r in requests] == [1, 2]
    assert run.request_messages(requests[0]) == [{"role": "user", "content": ROWS[0]["prompt"]}]
    assert requests[0].custom_id == "ifeval-1"


def test_eval_inputs_are_run_evals_format(tmp_path) -> None:
    records = [{**r, "raw_output": ANSWERS[r["prompt"]]} for r in ROWS[:2]]
    prompts, responses = run.write_eval_inputs(records, tmp_path, "ifeval")
    # "-responses.jsonl" makes run_eval name its outputs "ifeval-eval_results_*.jsonl".
    assert responses.name == "ifeval-responses.jsonl"
    assert load_jsonl(responses) == [
        {"prompt": r["prompt"], "response": ANSWERS[r["prompt"]]} for r in ROWS[:2]
    ]
    assert load_jsonl(prompts) == [
        {k: r[k] for k in ("key", "prompt", "instruction_id_list", "kwargs")} for r in ROWS[:2]
    ]


def test_run_checkpoints_retries_api_errors_and_scores(rows, tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(run, "run_scorer", fake_scorer)
    requests = run.build_requests("ifeval")
    out = tmp_path / "results.jsonl"

    def go(todo, backend):
        return generate(
            items=todo,
            worker=lambda r: run.generate_one(backend, r, run_id="t"),
            out_path=out,
            workers=2,
            keep=lambda rec: rec["status"] != "api_error",
            progress_every=0,
        )

    counts = go(requests, FakeBackend(fail={ROWS[1]["prompt"]}))
    assert counts["dropped"] == 1

    todo = pending(requests, run.done_keys(load_jsonl(out)), run.resume_key)
    assert [r.key for r in todo] == [2]
    go(todo, FakeBackend())
    assert pending(requests, run.done_keys(load_jsonl(out)), run.resume_key) == []

    metrics, summary = run.evaluate_run(tmp_path, keys={run.resume_key(r) for r in requests})
    values = metrics.set_index("metric")["value"]
    assert values["prompt_level_strict_acc"] == pytest.approx(1 / 3)
    assert values["inst_level_strict_acc"] == pytest.approx(2 / 4)
    assert values["truncated_rate"] == 0
    assert metrics.loc[metrics["primary"], "metric"].tolist() == ["prompt_level_strict_acc"]
    assert summary["ifeval"]["by_category_strict"] == {"change_case": 0.0, "punctuation": 1.0}
    assert (tmp_path / "predictions" / "ifeval.csv").exists()
    assert "prompt/strict" in run.report(metrics)


def test_limit_scores_only_the_prompts_answered(rows, tmp_path, monkeypatch) -> None:
    """run_eval counts a missing response as failed, so unanswered prompts stay out."""
    seen = []
    monkeypatch.setattr(
        run, "run_scorer", lambda p, r, d: (seen.extend(load_jsonl(p)), fake_scorer(p, r, d))
    )
    requests = run.build_requests("ifeval", limit=1)
    recs = [run.generate_one(FakeBackend(), r, run_id="t") for r in requests]
    (tmp_path / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    metrics, _ = run.evaluate_run(tmp_path, keys={run.resume_key(r) for r in requests})
    assert [r["key"] for r in seen] == [1]
    assert metrics.set_index("metric")["value"]["prompt_level_strict_acc"] == 1.0


def test_truncated_answer_is_kept_as_empty(rows) -> None:
    class Empty(ModelBackend):
        def generate(self, messages, **overrides) -> Response:
            return Response(text="", reasoning="ran out of tokens")

    rec = run.generate_one(Empty(), run.build_requests("ifeval", limit=1)[0], run_id="t")
    assert rec["status"] == "truncated" and rec["raw_output"] == ""
    assert run.done_keys([rec]) == {("ifeval", 1)}


def _evaluate_module():
    import importlib.util

    path = Path(__file__).resolve().parent.parent / "scripts" / "evaluate.py"
    spec = importlib.util.spec_from_file_location("evaluate_script", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "argv, expected",
    [
        (["--task", "ifeval"], 2048),
        (["--task", "ifbench", "--max-output-tokens", "512"], 512),
        (["--task", "chemllmbench"], 1024),
    ],
)
def test_token_cap_defaults(argv, expected) -> None:
    module = _evaluate_module()
    # Any model in chemberta4/model_profiles.py; an unknown one is refused.
    args = module.build_parser().parse_args([*argv, "--model", "hosted_vllm/Qwen/Qwen3.8-27B"])
    assert module.resolve(args, {}).max_output_tokens == expected


@pytest.mark.skipif(not os.getenv("IFBENCH_DIR"), reason="needs $IFBENCH_DIR (an IFBench checkout)")
def test_real_scorer_on_known_answers(rows, tmp_path) -> None:
    records = [
        {**r, "raw_output": ANSWERS[r["prompt"]], "status": "ok", "benchmark": "ifeval"}
        for r in ROWS
    ]
    (tmp_path / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    metrics, summary = run.evaluate_run(tmp_path)
    values = metrics.set_index("metric")["value"]
    # 1 follows everything; 2 is not lowercase; 3 is lowercase but has a comma.
    assert values["prompt_level_strict_acc"] == pytest.approx(1 / 3)
    assert values["inst_level_strict_acc"] == pytest.approx(2 / 4)
    assert (tmp_path / "eval" / "report.txt").read_text().strip()
