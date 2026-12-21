"""The row object the scoring code passes around.

One :class:`Item` per generated answer. The parsers and metric functions in
this package read ``query``/``gold``/``answer`` and write back ``extracted``,
``judge_output`` and ``scores``, so one item carries a row's whole scoring
history.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Item:
    """One benchmark row, carried through parsing -> (judge) -> metrics."""

    idx: int
    query: str
    gold: Any
    answer: Any  # raw model answer
    filename: str  # text: the `filename` column, multimodal: the `file_path` column
    task_code: str = ""
    shot: str = "0shot"
    img_name: str | None = None
    extracted: Any = None  # answer after the rule-based parser
    judge_output: str | None = None  # raw LLM-judge reply, where a judge was used
    scores: dict = field(default_factory=dict)  # per-item metric values
