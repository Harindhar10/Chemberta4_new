"""Run IFEval or IFBench against a backend and score with IFBench's ``run_eval``.

One request per prompt: the prompt is sent as a single user message with no
system prompt, as both benchmarks' own setups do. Each answer is checkpointed
to ``results.jsonl`` as it arrives, so a run can be resumed.

Scoring never reads a stored judgement. It writes the stored answers in the
format ``run_eval.py`` reads, runs that script from the pinned IFBench checkout
(:mod:`chemberta4.tasks.instruction_following.data`), and averages the
per-prompt results it writes. Old generations can therefore be scored again
under a newer checkout without generating them again.
"""

from __future__ import annotations

import json
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, NamedTuple

import pandas as pd

from chemberta4.evaluation.backends.base import ModelBackend, Response, usage_fields
from chemberta4.evaluation.runner import load_jsonl
from chemberta4.tasks.instruction_following import data

#: The headline number per benchmark: prompt-level strict is what model cards
#: quote for IFEval; the IFBench paper reports prompt-level loose.
PRIMARY = {"ifeval": "prompt_level_strict_acc", "ifbench": "prompt_level_loose_acc"}

STRATEGY = "none"  # both benchmarks are zero-shot; kept so the metrics frame matches ChemLLMBench's


class Request(NamedTuple):
    """One prompt, carrying everything the scorer needs alongside it."""

    benchmark: str
    key: int
    prompt: str
    instruction_id_list: list[str]
    kwargs: list[dict[str, Any]]

    @property
    def custom_id(self) -> str:
        return f"{self.benchmark}-{self.key}"


def build_requests(benchmark: str, limit: int | None = None) -> list[Request]:
    """Every request of ``benchmark``; ``limit`` keeps the first N prompts."""
    rows = data.load(benchmark)
    if limit is not None:
        rows = rows[:limit]
    return [
        Request(benchmark, int(r["key"]), r["prompt"], r["instruction_id_list"], r["kwargs"])
        for r in rows
    ]


def resume_key(request: Request) -> tuple[str, int]:
    """The (benchmark, key) that identifies a request in the checkpoint."""
    return request.benchmark, request.key


def record_key(rec: dict[str, Any]) -> tuple[str, int]:
    return rec["benchmark"], int(rec["key"])


def done_keys(records: Iterable[dict[str, Any]]) -> set[tuple[str, int]]:
    """Keys of the stored records, excluding API failures so a re-run retries them."""
    return {record_key(rec) for rec in records if rec.get("status") != "api_error"}


def request_messages(request: Request) -> list[dict[str, Any]]:
    """The chat messages for one request: the prompt alone, as a user turn."""
    return [{"role": "user", "content": request.prompt}]


def request_metadata(request: Request, run_id: str) -> dict[str, Any]:
    """litellm metadata for Langfuse grouping (used by the vLLM backend only)."""
    return {
        "session_id": run_id,
        "trace_name": request.benchmark,
        "generation_name": "respond",
        "tags": [request.benchmark, "local"],
        "trace_metadata": {"benchmark": request.benchmark, "key": request.key},
    }


def make_record(
    backend: ModelBackend,
    request: Request,
    messages: list[dict[str, Any]],
    response: Response,
    *,
    run_id: str,
    thinking: bool = False,
    thinking_effort: str | None = None,
) -> dict[str, Any]:
    """The stored record for one response, whether real time or from a batch.

    ``api_error`` records are not kept, so the next run retries them.
    ``truncated`` means the token cap ended the response before any answer; it
    is kept and scored as an empty answer, which follows no instruction.
    """
    if not response.ok:
        status, error = "api_error", response.text
    else:
        status, error = ("truncated" if response.truncated else "ok"), None
    return {
        "run_id": run_id,
        "model": getattr(backend, "model", "unknown"),
        "provider": getattr(backend, "provider", "") or "local",
        "thinking": thinking,
        "thinking_effort": thinking_effort if thinking else None,
        "benchmark": request.benchmark,
        "key": request.key,
        "custom_id": request.custom_id,
        "prompt": request.prompt,
        "instruction_id_list": request.instruction_id_list,
        "kwargs": request.kwargs,
        "messages": messages,
        "raw_output": response.text,
        "reasoning": response.reasoning,
        "status": status,
        "error": error,
        "stop_reason": response.stop_reason or None,
        **usage_fields(response.usage),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


def generate_one(
    backend: ModelBackend,
    request: Request,
    *,
    run_id: str,
    thinking: bool = False,
    thinking_effort: str | None = None,
) -> dict[str, Any]:
    """Send one request and return its record."""
    messages = request_messages(request)
    response = backend.generate(messages, metadata=request_metadata(request, run_id))
    return make_record(
        backend, request, messages, response,
        run_id=run_id, thinking=thinking, thinking_effort=thinking_effort,
    )


# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------
def write_eval_inputs(records: list[dict[str, Any]], eval_dir: Path, benchmark: str) -> tuple[Path, Path]:
    """The two files ``run_eval.py`` reads, holding only the prompts answered.

    ``run_eval`` counts a prompt with no response as failed, so with ``--limit``
    or a partial run the prompt file must hold only the scored prompts.
    """
    eval_dir.mkdir(parents=True, exist_ok=True)
    prompts = eval_dir / f"{benchmark}-prompts.jsonl"
    # "<name>-responses.jsonl" makes run_eval name its outputs "<name>-eval_results_*.jsonl".
    responses = eval_dir / f"{benchmark}-responses.jsonl"
    with open(prompts, "w", encoding="utf-8") as fp, open(responses, "w", encoding="utf-8") as fr:
        for rec in records:
            fp.write(json.dumps({
                "key": rec["key"], "prompt": rec["prompt"],
                "instruction_id_list": rec["instruction_id_list"], "kwargs": rec["kwargs"],
            }) + "\n")
            fr.write(json.dumps({"prompt": rec["prompt"], "response": rec["raw_output"]}) + "\n")
    return prompts, responses


def run_scorer(prompts: Path, responses: Path, eval_dir: Path) -> None:
    """Run IFBench's ``run_eval.py``, unchanged, from the pinned checkout.

    Its printed report is saved to ``eval_dir/report.txt``.
    """
    checkout = data.ensure_ifbench()
    proc = subprocess.run(
        [
            sys.executable, "-m", "run_eval",
            f"--input_data={prompts.resolve()}",
            f"--input_response_data={responses.resolve()}",
            f"--output_dir={eval_dir.resolve()}",
        ],
        cwd=checkout, capture_output=True, text=True,
    )
    (eval_dir / "report.txt").write_text(proc.stdout)
    if proc.returncode != 0:
        raise RuntimeError(f"IFBench run_eval failed ({proc.returncode}):\n{proc.stderr[-2000:]}")


def aggregate(outputs: list[dict[str, Any]]) -> dict[str, Any]:
    """Prompt- and instruction-level accuracy over ``run_eval``'s output rows.

    The same sums as IFBench's ``print_report``, plus the accuracy per
    instruction category (the id before the ``:``).

    >>> rows = [
    ...     {"instruction_id_list": ["a:x", "b:y"], "follow_instruction_list": [True, False]},
    ...     {"instruction_id_list": ["a:z"], "follow_instruction_list": [True]},
    ... ]
    >>> out = aggregate(rows)
    >>> out["prompt_level"], out["inst_level"], out["by_category"]
    (0.5, 0.6666666666666666, {'a': 1.0, 'b': 0.0})
    """
    prompts = len(outputs)
    followed = sum(all(o["follow_instruction_list"]) for o in outputs)
    total = defaultdict(int)
    hit = defaultdict(int)
    for o in outputs:
        for iid, ok in zip(o["instruction_id_list"], o["follow_instruction_list"]):
            total[iid.split(":")[0]] += 1
            hit[iid.split(":")[0]] += bool(ok)
    n_inst = sum(total.values())
    return {
        "prompt_level": followed / prompts if prompts else None,
        "inst_level": sum(hit.values()) / n_inst if n_inst else None,
        "by_category": {c: hit[c] / total[c] for c in sorted(total)},
    }


def evaluate_run(
    run_dir: str | Path,
    keys: set[tuple[str, int]] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Score ``run_dir/results.jsonl`` with IFBench's ``run_eval``.

    Parameters
    ----------
    keys:
        Score only these (benchmark, key) pairs, normally the requests of the
        current run. ``None`` scores everything in the checkpoint.

    Returns
    -------
    (metrics, summary)
        ``metrics`` is a long frame with one row per (benchmark, metric), in
        the ChemLLMBench layout (``task``, ``k``, ``strategy``, ``metric``,
        ``value``, ``primary``, ``n``) so the W&B and Hub helpers take it as
        is. ``summary`` also holds the per-category accuracies.

    ``run_eval``'s inputs, outputs and report go to ``run_dir/eval/``, and a
    per-prompt table to ``run_dir/predictions/<benchmark>.csv``.
    """
    run_dir = Path(run_dir)
    by_bench: dict[str, dict[int, dict[str, Any]]] = defaultdict(dict)
    for rec in load_jsonl(run_dir / "results.jsonl"):
        if rec.get("status") == "api_error":
            continue
        if keys is not None and record_key(rec) not in keys:
            continue
        by_bench[rec["benchmark"]][int(rec["key"])] = rec

    rows: list[dict[str, Any]] = []
    summary: dict[str, Any] = {}
    for bench in [b for b in data.BENCHMARKS if b in by_bench]:
        records = [by_bench[bench][k] for k in sorted(by_bench[bench])]
        eval_dir = run_dir / "eval"
        prompts, responses = write_eval_inputs(records, eval_dir, bench)
        run_scorer(prompts, responses, eval_dir)

        modes: dict[str, list[dict[str, Any]]] = {}
        for mode in ("strict", "loose"):
            path = eval_dir / f"{bench}-eval_results_{mode}.jsonl"
            modes[mode] = load_jsonl(path)
        strict, loose = aggregate(modes["strict"]), aggregate(modes["loose"])
        metrics = {
            "prompt_level_strict_acc": strict["prompt_level"],
            "inst_level_strict_acc": strict["inst_level"],
            "prompt_level_loose_acc": loose["prompt_level"],
            "inst_level_loose_acc": loose["inst_level"],
            "truncated_rate": sum(r["status"] == "truncated" for r in records) / len(records),
        }
        summary[bench] = {
            "primary_metric": PRIMARY[bench],
            "n": len(records),
            **metrics,
            "by_category_strict": strict["by_category"],
            "by_category_loose": loose["by_category"],
        }
        for name, value in metrics.items():
            rows.append({
                "task": bench, "k": 0, "strategy": STRATEGY, "metric": name,
                "value": value, "primary": name == PRIMARY[bench], "n": len(records),
            })

        # run_eval writes its rows in prompt-file order, which is ``records``'.
        pred_dir = run_dir / "predictions"
        pred_dir.mkdir(exist_ok=True)
        pd.DataFrame({
            "key": [r["key"] for r in records],
            "instruction_id_list": [";".join(r["instruction_id_list"]) for r in records],
            "status": [r["status"] for r in records],
            "follow_all_strict": [o["follow_all_instructions"] for o in modes["strict"]],
            "follow_all_loose": [o["follow_all_instructions"] for o in modes["loose"]],
            "raw_output": [r["raw_output"] for r in records],
        }).to_csv(pred_dir / f"{bench}.csv", index=False)

    with open(run_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    return pd.DataFrame(rows), summary


def report(metrics: pd.DataFrame) -> str:
    """One line per benchmark with the four accuracies; ``*`` marks the headline one."""
    if metrics.empty:
        return "nothing scored"
    names = ["prompt_level_strict_acc", "inst_level_strict_acc",
             "prompt_level_loose_acc", "inst_level_loose_acc"]
    lines = [f"{'benchmark':<10} {'prompt/strict':>14} {'inst/strict':>12} "
             f"{'prompt/loose':>13} {'inst/loose':>11}  n"]
    for bench, group in metrics.groupby("task", sort=False):
        values = group.set_index("metric")
        cells = []
        for name, width in zip(names, (14, 12, 13, 11)):
            star = "*" if values.loc[name, "primary"] else " "
            cells.append(f"{values.loc[name, 'value']:.4f}{star}".rjust(width))
        lines.append(f"{bench:<10} {' '.join(cells)}  {int(group['n'].iloc[0])}")
    return "\n".join(lines)
