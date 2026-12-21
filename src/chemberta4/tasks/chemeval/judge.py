"""The LLM judge ChemEval's scoring needs.

Two kinds of task go through a judge:

- **Scored tasks** (the reference's ``Before_rating`` folder): the judge rates
  the answer and the rating *is* the score.
- **Multimodal code-scored tasks**: the official pipeline sends every raw
  answer through the judge first, which only *extracts* the answer; the
  rule-based extractor and the metric then run on what it returned.

The prompts live in ``scoring/metrics/llm_score.py`` and the replies are turned
into scores there too; this module only sends them.

The default judge is the official one, ``gpt-4o-2024-08-06``, called through
the closed-source backend; a ``hosted_vllm/...`` judge goes to a vLLM server.

Replies are cached in a JSONL file keyed by (model, prompt), so re-scoring a
run does not call, or bill, the judge again. The cache sits in the run
directory, next to the generations it scores.
"""

from __future__ import annotations

import hashlib
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from chemberta4.evaluation.backends.base import ModelBackend
from chemberta4.evaluation.runner import load_jsonl

#: The judge the official ChemEval evaluation uses, and the default here.
DEFAULT_JUDGE_MODEL = "gpt-4o-2024-08-06"

#: Values of ``--judge-model`` that turn the judge off.
NO_JUDGE = frozenset({"", "none", "null", "off", "false"})

#: Output cap for a judge reply. Ratings are a few tokens, but a multimodal
#: extraction repeats the answer it extracts (a SMILES list, a reaction).
JUDGE_MAX_OUTPUT_TOKENS = 8192


def judge_model_or_none(model: str | None) -> str | None:
    """The judge model id, or ``None`` when the judge was turned off.

    >>> judge_model_or_none("gpt-4o-2024-08-06")
    'gpt-4o-2024-08-06'
    >>> judge_model_or_none("none") is None, judge_model_or_none(None) is None
    (True, True)
    >>> judge_model_or_none("  OFF ") is None
    True
    """
    if model is None or str(model).strip().lower() in NO_JUDGE:
        return None
    return str(model).strip()


class Judge:
    """Sends judge prompts through a backend and caches the replies.

    Parameters
    ----------
    backend:
        Any :class:`~chemberta4.evaluation.backends.base.ModelBackend`. The
        judge is a second model, so it normally has its own backend and model
        id, separate from the one being evaluated.
    name:
        The judge's model id. It is part of the cache key, so replies from one
        judge are never reused for another.
    cache_path:
        JSONL cache. Read on construction and appended to as replies arrive.
    """

    def __init__(
        self,
        backend: ModelBackend,
        name: str,
        cache_path: str | Path | None = None,
        workers: int = 8,
    ) -> None:
        self.backend = backend
        self.name = name
        self.workers = workers
        self.cache_path = Path(cache_path) if cache_path else None
        self.cache: dict[str, str] = {}
        self.n_calls = 0
        self._lock = threading.Lock()
        if self.cache_path:
            self.cache = {
                rec["key"]: rec["reply"]
                for rec in load_jsonl(self.cache_path)
                if "key" in rec and "reply" in rec
            }

    def _key(self, prompt: str) -> str:
        return hashlib.sha256(f"{self.name}\n{prompt}".encode()).hexdigest()

    def _ask(self, prompt: str) -> str | None:
        """One reply, from the cache when it is there. ``None`` when the call failed.

        A failed call is not cached, so the next scoring run retries it, the
        same way a failed generation is left out of the checkpoint.
        """
        key = self._key(prompt)
        if key in self.cache:
            return self.cache[key]
        response = self.backend.generate([{"role": "user", "content": prompt}])
        if not response.ok or not response.text.strip():
            return None
        reply = response.text.strip()
        with self._lock:
            self.n_calls += 1
            self.cache[key] = reply
            if self.cache_path:
                with open(self.cache_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"key": key, "reply": reply}, ensure_ascii=False) + "\n")
                    f.flush()
        return reply

    def ask_many(self, prompts: list[str]) -> list[str | None]:
        """Replies in the same order as ``prompts``, ``None`` where a call failed.

        A prompt that appears more than once is asked once: without this, two
        threads would miss the cache at the same time and both pay for it.
        """
        unique = list(dict.fromkeys(prompts))
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            replies = dict(zip(unique, pool.map(self._ask, unique)))
        return [replies[prompt] for prompt in prompts]
