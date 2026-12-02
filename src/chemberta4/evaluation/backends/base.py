"""The one interface every model goes through.

A task builds chat messages and asks a backend to complete them; it never knows
whether the answer came from a vLLM server, Claude or GPT. See ``vllm_server.py``
for vLLM and ``closed.py`` for the Anthropic and OpenAI APIs.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Response:
    """One completion.

    Attributes
    ----------
    text:
        The answer with any reasoning trace removed, ready to parse.
    reasoning:
        The reasoning trace, from the server's own field or split off ``text``.
        Empty when the model did not think.
    status:
        HTTP-style status: 200 on success, anything else means ``text`` holds an
        error message and the caller should not checkpoint the record.
    usage:
        Token counts as reported, with whatever keys the provider sent.
    stop_reason:
        Why generation stopped, as the provider names it (``max_tokens``,
        ``length``, ...). Empty when the backend does not report it.
    """

    text: str
    reasoning: str = ""
    status: int = 200
    usage: dict[str, Any] = field(default_factory=dict)
    stop_reason: str = ""

    @property
    def truncated(self) -> bool:
        """The token cap ended the response before any answer arrived."""
        hit_cap = self.stop_reason in ("max_tokens", "length")
        return (bool(self.reasoning) or hit_cap) and not self.text.strip()

    @property
    def ok(self) -> bool:
        return self.status == 200


def usage_fields(usage: dict[str, Any]) -> dict[str, Any]:
    """The token-usage fields every stored generation record carries.

    ``total_tokens`` is everything the call consumed: uncached input, cache
    reads and writes, and output. Reasoning tokens are already inside
    ``output_tokens`` for every provider here, so they are not added again.
    ``reasoning_tokens`` stays ``None`` when the provider does not report it
    (Anthropic, many vLLM versions); ``reasoning_chars`` is the fallback.

    Examples
    --------
    >>> f = usage_fields({"input_tokens": 100, "cache_read_tokens": 900,
    ...                   "output_tokens": 50, "reasoning_tokens": 30})
    >>> f["total_tokens"], f["reasoning_tokens"], f["cost_usd"]
    (1050, 30, None)
    >>> usage_fields({})["total_tokens"], usage_fields({})["reasoning_tokens"]
    (0, None)
    """
    counts = {
        key: usage.get(key) or 0
        for key in ("input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens")
    }
    return {
        "input_tokens": counts["input_tokens"],
        "output_tokens": counts["output_tokens"],
        "reasoning_tokens": usage.get("reasoning_tokens"),
        "reasoning_chars": usage.get("reasoning_chars") or 0,
        "cache_read_tokens": counts["cache_read_tokens"],
        "cache_write_tokens": counts["cache_write_tokens"],
        "total_tokens": sum(counts.values()),
        "cost_usd": usage.get("cost_usd"),
    }


class ModelBackend(ABC):
    """A model that completes chat messages."""

    @abstractmethod
    def generate(self, messages: list[dict[str, Any]], **overrides: Any) -> Response:
        """Complete ``messages`` and return the answer.

        Parameters
        ----------
        messages:
            OpenAI-format chat messages. String content only: a vLLM server
            will not take the ``[{"type": "text", ...}]`` parts form.
        **overrides:
            Per-call sampling overrides, e.g. ``temperature`` or
            ``max_output_tokens``, taking precedence over the backend's defaults.

        Returns
        -------
        Response
            Never raises for a server-side failure; those come back with a
            non-200 ``status`` so a run can record the failure and retry later.
        """
