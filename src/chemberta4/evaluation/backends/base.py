"""The one interface every model goes through.

A task builds chat messages and asks a backend to complete them; it never knows
whether the answer came from a vLLM server, Claude or GPT. Two backends exist:
``vllm_server.py`` for a model served by vLLM and ``closed_source.py`` for a
hosted API; :func:`chemberta4.evaluation.backends.create_backend` picks one
from the model id.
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
    finish_reason:
        Why generation stopped, as the provider reported it (``"stop"``,
        ``"length"``, ``"content_filter"``, ...), or ``None`` when unknown.
        ``"length"`` with an empty ``text`` is a truncated answer even when no
        reasoning trace came back, which is the case for OpenAI's reasoning
        models.
    """

    text: str
    reasoning: str = ""
    status: int = 200
    usage: dict[str, Any] = field(default_factory=dict)
    finish_reason: str | None = None

    @property
    def ok(self) -> bool:
        return self.status == 200

    @property
    def truncated(self) -> bool:
        """The token cap ended the call before any answer arrived.

        >>> Response("", reasoning="I should", finish_reason="length").truncated
        True
        >>> Response("", finish_reason="length").truncated
        True
        >>> Response("", finish_reason="content_filter").truncated, Response("42").truncated
        (False, False)
        """
        if not self.ok or self.text.strip():
            return False
        return bool(self.reasoning) or self.finish_reason == "length"


class ModelBackend(ABC):
    """A model that completes chat messages."""

    @abstractmethod
    def generate(self, messages: list[dict[str, Any]], **overrides: Any) -> Response:
        """Complete ``messages`` and return the answer.

        Parameters
        ----------
        messages:
            OpenAI-format chat messages. Prefer string content for text: a
            vLLM server only takes the ``[{"type": "text", ...}]`` parts form
            when the message carries an image as well.
        **overrides:
            Per-call sampling overrides, e.g. ``temperature`` or
            ``max_output_tokens``, taking precedence over the backend's defaults.

        Returns
        -------
        Response
            Never raises for a server-side failure; those come back with a
            non-200 ``status`` so a run can record the failure and retry later.
        """
