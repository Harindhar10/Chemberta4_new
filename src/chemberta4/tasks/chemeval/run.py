"""Run ChemEval against a backend: one generate half, one evaluate half.

Both modalities go through the same two steps, and the file between them is the
only interface:

1. ``generate``: one request per dataset row, each answer appended to
   ``results.jsonl`` in the run directory. That file is the run's log and its
   checkpoint, exactly as for the other tasks in this repo: an interrupted run
   is restarted with the same command and only generates what is missing.
2. ``evaluate``: reads ``results.jsonl`` back, re-runs the copied parsers and
   metrics over it, and writes the scores. It sends no generation request, so
   re-scoring a finished run is free and a parser or metric fix can be applied
   to answers that already exist.

The record a text row and a multimodal row produce has the same fields, so the
evaluate half needs the modality only to pick which routing table to read.
"""

from __future__ import annotations

import json
import re
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

import pandas as pd

from chemberta4.evaluation.backends.base import ModelBackend
from chemberta4.evaluation.runner import load_jsonl
from chemberta4.tasks.chemeval.data import Request
from chemberta4.tasks.chemeval.images import content_parts
from chemberta4.tasks.chemeval.judge import Judge
from chemberta4.tasks.chemeval.scoring.aggregate import aggregate, file_record
from chemberta4.tasks.chemeval.scoring.items import Item
from chemberta4.tasks.chemeval.scoring.names_image import IMAGE_ROW_ROUTE, resolve_image_task
from chemberta4.tasks.chemeval.scoring.names_text import METRICS_USED, TASK_CODE, TASK_NAME_EN

#: The one file ``generate`` writes and ``evaluate`` reads, in every modality.
GENERATIONS = "results.jsonl"


# --------------------------------------------------------------------------
# Grouping
# --------------------------------------------------------------------------
def group_of(filename: str, shot: str, img_name: str | None, modality: str) -> str:
    """The scoring group a row belongs to.

    A group is what the official scripts score in one go: one task file, in one
    shot setting. Two files need more than their name:

    - a text task file holds both shot settings for the five Advanced-Knowledge
      tasks, so the shot is part of the group;
    - the multimodal polarity file holds a classification task and a regression
      task, told apart by the ``PC_`` / ``PR_`` prefix of ``img_name``.

    >>> group_of("BBBP_test.json", "3shot", None, "text")
    'BBBP_test.json [3shot]'
    >>> group_of("极性_20.json", "0shot", "PR_3", "multimodal")
    '极性_20.json [PR_]'
    >>> group_of("ESOL_20.json", "0shot", None, "multimodal")
    'ESOL_20.json'
    """
    if modality == "text":
        return f"{filename} [{shot}]"
    if filename in IMAGE_ROW_ROUTE:
        prefix = next(
            p for p in IMAGE_ROW_ROUTE[filename] if (img_name or "").startswith(p)
        )
        return f"{filename} [{prefix}]"
    return filename


def request_group(request: Request) -> str:
    """The group of a request, for the run's ``tasks/<group>.jsonl`` files."""
    return group_of(request.filename, request.shot, request.img_name, request.modality)


def record_group(rec: dict[str, Any]) -> str:
    """The group of a stored record."""
    return group_of(rec["filename"], rec["shot"], rec.get("img_name"), rec["modality"])


# --------------------------------------------------------------------------
# Resume
# --------------------------------------------------------------------------
def resume_key(request: Request) -> int:
    """The row that identifies a request in the checkpoint."""
    return request.row


def record_key(rec: dict[str, Any]) -> int:
    return int(rec["row"])


def done_keys(records: Iterable[dict[str, Any]]) -> set[int]:
    """Rows already answered, excluding API failures so a re-run retries them."""
    return {record_key(rec) for rec in records if rec.get("status") != "api_error"}


# --------------------------------------------------------------------------
# Generate
# --------------------------------------------------------------------------
def generate_one(
    backend: ModelBackend,
    request: Request,
    *,
    run_id: str,
    image_of: Callable[[int], Any] | None = None,
    thinking: bool = False,
    thinking_effort: str | None = None,
) -> dict[str, Any]:
    """Send one row and return the record to store.

    ``image_of`` is required for a multimodal request and is what fetches that
    row's image from the dataset.

    The status tells three outcomes apart:

    - ``api_error``: the call failed. The caller does not store it, so the next
      run retries the row.
    - ``truncated``: the model reasoned until the token cap and never answered.
    - ``ok``: there is an answer. Whether it can be parsed is decided at scoring
      time, not here, because the parsers may change after a run.
    """
    if request.modality == "multimodal":
        if image_of is None:
            raise ValueError("a multimodal request needs image_of to fetch its image")
        content: Any = content_parts(request.query, image_of(request.row))
    else:
        content = request.query

    messages: list[dict[str, Any]] = []

    messages.append({"role": "user", "content": content})

    response = backend.generate(
        messages,
        metadata={
            "session_id": run_id,
            "trace_name": f"chemeval/{request.task_code}",
            "generation_name": "predict",
            "tags": [
                request.modality,
                request.task_code,
                request.shot,
                getattr(backend, "provider", "local"),
            ],
            "trace_metadata": {
                "modality": request.modality,
                "row": request.row,
                "filename": request.filename,
                "task_code": request.task_code,
                "shot": request.shot,
            },
        },
    )

    if not response.ok:
        status, error = "api_error", response.text
    elif response.truncated:
        status, error = "truncated", None
    else:
        status, error = "ok", None

    usage = response.usage
    return {
        "run_id": run_id,
        "model": getattr(backend, "model", "unknown"),
        "provider": getattr(backend, "provider", "local"),
        "modality": request.modality,
        "thinking": thinking,
        "thinking_effort": thinking_effort if thinking else None,
        "row": request.row,
        "custom_id": request.custom_id,
        "filename": request.filename,
        "img_name": request.img_name,
        "shot": request.shot,
        "task_code": request.task_code,
        "query": request.query,
        "target": request.gold,
        # `answer` is what the ChemEval scorers call the raw model output, and
        # the evaluate half reads it under that name.
        "answer": response.text,
        "reasoning": response.reasoning,
        "status": status,
        "error": error,
        "finish_reason": response.finish_reason,
        "input_tokens": usage.get("input_tokens", 0),
        "output_tokens": usage.get("output_tokens", 0),
        "reasoning_tokens": usage.get("reasoning_tokens"),
        "reasoning_chars": usage.get("reasoning_chars", 0),
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


# --------------------------------------------------------------------------
# Evaluate
# --------------------------------------------------------------------------
def _task_meta(rec: dict[str, Any]) -> tuple[str, str, str]:
    """``(task_code, task_name, primary_metric)`` for one record's task file."""
    filename = rec["filename"]
    if rec["modality"] == "text":
        return TASK_CODE[filename], TASK_NAME_EN[filename], METRICS_USED[filename][0]
    code, metrics_used = resolve_image_task(filename, rec.get("img_name"))
    return code, code, metrics_used[0]


def _items(records: list[dict[str, Any]]) -> list[Item]:
    """Scoring items for the records of one group, in row order."""
    return [
        Item(
            idx=rec["row"],
            query=rec.get("query", ""),
            gold=rec["target"],
            answer=rec.get("answer"),
            filename=rec["filename"],
            task_code=rec["task_code"],
            shot=rec["shot"],
            img_name=rec.get("img_name"),
        )
        for rec in sorted(records, key=record_key)
    ]


def evaluate_run(
    run_dir: str | Path,
    modality: str,
    *,
    judge: Judge | None = None,
    rows: set[int] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Score ``run_dir/results.jsonl`` and write this run's score files.

    Parameters
    ----------
    judge:
        The LLM judge. Without one, an LLM-rated task cannot be scored at all
        and is reported as skipped, and a multimodal code-scored task is scored
        by running its rule-based extractor on the raw answer, which the
        official pipeline would have had the judge extract first. Both say so
        in the file's ``notes``.
    rows:
        Score only these dataset rows, normally the rows of the current run.
        The log can hold more, for example from an earlier run without
        ``--limit``. ``None`` scores everything in it.

    Returns
    -------
    (metrics, summary)
        ``metrics`` is a long frame with one row per (task file, shot, metric).
        ``summary`` is the paper's roll-up: level -> dimension -> task code.

    Writes ``per_file_scores.json``, ``summary.json``, ``metrics.csv`` and one
    CSV per group under ``predictions/``.
    """
    # Imported here, not at module level: the metric modules need rdkit, selfies
    # and numpy, which the generate half does not.
    from chemberta4.tasks.chemeval.scoring import route

    run_dir = Path(run_dir)
    records = [
        rec
        for rec in load_jsonl(run_dir / GENERATIONS)
        if rec.get("status") != "api_error"
        and rec.get("modality") == modality
        and (rows is None or record_key(rec) in rows)
    ]
    if not records:
        return pd.DataFrame(), {}

    # One record per row, last write wins, and groups in dataset order.
    by_row = {record_key(rec): rec for rec in records}
    groups: OrderedDict[str, list[dict[str, Any]]] = OrderedDict()
    for row in sorted(by_row):
        groups.setdefault(record_group(by_row[row]), []).append(by_row[row])

    file_records: list[dict[str, Any]] = []
    metric_rows: list[dict[str, Any]] = []
    predictions = run_dir / "predictions"
    for group, group_records in groups.items():
        items = _items(group_records)
        try:
            code, name, primary = _task_meta(group_records[0])
        except (KeyError, ValueError):
            # A log can hold a task file these tables do not know, for example
            # after the dataset gained one. Scoring the rest is still useful.
            print(f"[skip] {len(items)} row(s) of an unknown task file: {group}")
            continue
        if modality == "text":
            metrics, notes = route.evaluate_text_file(group_records[0]["filename"], items, judge)
        else:
            metrics, notes = route.evaluate_image_file(group_records[0]["filename"], items, judge)

        record = file_record(
            group,
            code,
            name,
            primary,
            len(items),
            metrics,
            notes,
            shot=group_records[0]["shot"] if modality == "text" else None,
        )
        file_records.append(record)
        print(f"{code:<13} {primary:<11} {_shown(record):>10}  {group}")

        for metric, value in record["metrics"].items():
            # `skipped` is a flag, not a score, and bool is a subclass of int.
            if value is None or (isinstance(value, (int, float)) and not isinstance(value, bool)):
                metric_rows.append(
                    {
                        "task": code,
                        "file": group,
                        "shot": record.get("shot", "0shot"),
                        "metric": metric,
                        "value": value,
                        "primary": metric == primary,
                        "n": len(items),
                    }
                )

        predictions.mkdir(exist_ok=True)
        _write_predictions(predictions, group, items)

    summary = aggregate(file_records, modality)
    _write_json(run_dir / "per_file_scores.json", {r["filename"]: r for r in file_records})
    _write_json(run_dir / "summary.json", summary)
    return pd.DataFrame(metric_rows), summary


def _shown(record: dict[str, Any]) -> Any:
    """The primary score as the console line prints it."""
    if record["metrics"].get("skipped"):
        return "skipped"
    return "n/a" if record["primary_score"] is None else record["primary_score"]


def _write_json(path: Path, payload: Any) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, default=str)


def group_slug(group: str) -> str:
    """A file name for a group. Task file names hold path separators and spaces.

    >>> group_slug("BBBP_test.json [3shot]")
    'BBBP_test.json_3shot.csv'
    """
    return re.sub(r"[^\w.-]+", "_", group).strip("_") + ".csv"


def _write_predictions(out_dir: Path, group: str, items: list[Item]) -> None:
    """One CSV per group: every row's answer, what was extracted and its scores."""
    pd.DataFrame(
        {
            "row": [it.idx for it in items],
            "img_name": [it.img_name for it in items],
            "raw_answer": [it.answer for it in items],
            "extracted": [it.extracted for it in items],
            "gold": [it.gold for it in items],
            "judge_output": [it.judge_output for it in items],
            "scores": [json.dumps(it.scores, ensure_ascii=False, default=str) for it in items],
        }
    ).to_csv(out_dir / group_slug(group), index=False, encoding="utf-8")


def report(metrics: pd.DataFrame) -> str:
    """A one-line-per-task-file summary of the primary metrics."""
    if metrics.empty:
        return "nothing scored"
    head = metrics[metrics["primary"]]
    lines = [f"{'task':<13} {'shot':<7} {'metric':<11} {'value':>8}  n  file"]
    for r in head.itertuples():
        value = "" if r.value is None or pd.isna(r.value) else f"{r.value:.4f}"
        lines.append(
            f"{r.task:<13} {r.shot:<7} {r.metric:<11} {value:>8}  {r.n}  {r.file}"
        )
    return "\n".join(lines)
