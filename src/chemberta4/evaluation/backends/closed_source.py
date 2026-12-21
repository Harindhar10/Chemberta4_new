from __future__ import annotations

import random
import time
from typing import Any

from chemberta4.deepretro.llm_helpers import (
    build_completion_params,
    coerce_response_text,
    looks_like_local_model,
    resolve_model_selection,
)
from chemberta4.deepretro.llm_trace import reasoning_text
from chemberta4.evaluation.backends.base import ModelBackend, Response
from chemberta4.evaluation.thinking import split_thinking

#: ``--thinking-effort`` -> the ``reasoning_effort`` hosted APIs accept.
CLOSED_EFFORT_LEVELS: dict[str, str] = {
    "low": "low",
    "medium": "medium",
    "high": "high",
    "max": "high",
}

#: Statuses a retry cannot fix: bad request (including context-length and
#: content-policy errors), bad key, no access, unknown model, invalid params.
NON_RETRYABLE_STATUSES = frozenset({400, 401, 403, 404, 422})

#: Longest single wait between two attempts, in seconds.
MAX_RETRY_WAIT_S = 60.0


def error_status(exc: BaseException) -> int:
    """The HTTP status litellm attached to an exception, or 502 when it had none.

    >>> class E(Exception): status_code = 429
    >>> error_status(E()), error_status(ValueError())
    (429, 502)
    """
    status = getattr(exc, "status_code", None)
    return status if isinstance(status, int) and status >= 400 else 502


def is_retryable(status: int) -> bool:
    """Whether a failed call is worth sending again.

    >>> [is_retryable(s) for s in (400, 401, 404, 408, 429, 500, 502, 503)]
    [False, False, False, True, True, True, True, True]
    """
    return status not in NON_RETRYABLE_STATUSES


def missing_credentials(model: str) -> list[str]:
    """Environment variables litellm says ``model`` needs but are unset.

    Empty when everything is in place, and also when litellm cannot tell (an
    unknown provider, or litellm not installed): the first call will say so
    then. Used to fail before a run spends time, not halfway through it.
    """
    try:
        from litellm import validate_environment

        report = validate_environment(model=model)
    except Exception:  # unknown provider, litellm missing, or an API change
        return []
    if not isinstance(report, dict) or report.get("keys_in_environment", True):
        return []
    return [str(key) for key in report.get("missing_keys") or []]


class ClosedSourceBackend(ModelBackend):
    """A hosted model, called through litellm.

    Parameters
    ----------
    model:
        litellm model id, e.g. ``gpt-4o-2024-08-06`` or
        ``anthropic/claude-sonnet-4-5``. A ``hosted_vllm/`` id is refused: use
        :class:`~chemberta4.evaluation.backends.vllm_server.VLLMServerBackend`.
    temperature:
        Default sampling temperature. 0.0 for scored evaluations. Not sent to
        OpenAI reasoning models, which only take their default.
    max_output_tokens:
        Default output cap. A reasoning model with ``enable_thinking`` gets at
        least 8192, as in DeepRetro.
    enable_thinking, thinking_effort:
        Reasoning controls, sent as ``reasoning_effort`` to the models that
        take it (OpenAI o-series / gpt-5, Claude 4 and later).
    max_retries:
        Attempts per call for a retryable failure. A failure returns a non-200
        ``Response`` rather than raising, so the caller can leave the record
        out of the checkpoint and pick it up on the next run.
    retry_wait_s:
        First backoff; it doubles per attempt, with jitter, up to a minute.
    metadata:
        litellm metadata for callbacks, used for Langfuse grouping.
    """

    def __init__(
        self,
        model: str,
        *,
        temperature: float = 0.0,
        max_output_tokens: int = 1024,
        enable_thinking: bool = False,
        thinking_effort: str = "medium",
        max_retries: int = 5,
        retry_wait_s: float = 2.0,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        if looks_like_local_model(model):
            raise ValueError(
                f"{model} is served by vLLM; use VLLMServerBackend for hosted_vllm/ ids"
            )
        if max_retries < 1:
            raise ValueError("max_retries must be at least 1")
        self.model = model
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens
        self.enable_thinking = enable_thinking
        self.thinking_effort = thinking_effort
        self.max_retries = max_retries
        self.retry_wait_s = retry_wait_s
        self.metadata = metadata or {}

        selection = resolve_model_selection(model)
        #: The provider DeepRetro infers, recorded with every generation.
        self.provider = selection.provider
        #: OpenAI reasoning models think whether or not ``--thinking`` is set,
        #: so a small token cap can end them before any answer.
        self.always_reasons = selection.provider == "openai" and selection.requires_temperature_one
        # DeepRetro sends every unrecognised id down the Anthropic path; only a
        # real Claude model should get Anthropic's cache_control markers.
        self._anthropic_caching = selection.provider == "anthropic" and "claude" in model.lower()

    def completion_params(
        self, messages: list[dict[str, Any]], **overrides: Any
    ) -> dict[str, Any]:
        """litellm keyword arguments for one call.

        Everything provider-specific is decided by the copied builder; this
        resolves the defaults against per-call overrides and then corrects the
        few things the builder gets wrong for this backend (see the module
        docstring).

        >>> b = ClosedSourceBackend("gpt-4o-2024-08-06")
        >>> p = b.completion_params([{"role": "user", "content": "hi"}])
        >>> p["model"], p["max_completion_tokens"], p["temperature"], p["seed"], p["num_retries"]
        ('gpt-4o-2024-08-06', 1024, 0.0, 42, 0)
        >>> "api_base" in p or "extra_body" in p
        False
        >>> "temperature" in ClosedSourceBackend("o3-mini").completion_params([])
        False
        >>> ClosedSourceBackend("anthropic/claude-opus-4-1", enable_thinking=True,
        ...     thinking_effort="max").completion_params([])["reasoning_effort"]
        'high'
        """
        thinking = overrides.pop("enable_thinking", self.enable_thinking)
        effort = overrides.pop("thinking_effort", self.thinking_effort)
        params = build_completion_params(
            model=self.model,
            messages=messages,
            max_completion_tokens=overrides.pop("max_output_tokens", self.max_output_tokens),
            temperature=overrides.pop("temperature", self.temperature),
            enable_thinking=thinking,
            thinking_effort=CLOSED_EFFORT_LEVELS.get(effort, effort),
            metadata={**self.metadata, **overrides.pop("metadata", {})},
        )
        if self.always_reasons:
            params.pop("temperature", None)
        if not self._anthropic_caching:
            params["messages"] = messages
        # Retries are done in generate(), which knows which errors are worth it;
        # litellm retrying as well would multiply the attempts.
        params["num_retries"] = 0
        params["drop_params"] = True
        params.update(overrides)
        return params

    def _wait(self, attempt: int) -> None:
        delay = min(self.retry_wait_s * 2 ** (attempt - 1), MAX_RETRY_WAIT_S)
        time.sleep(delay * random.uniform(0.75, 1.25))

    def generate(self, messages: list[dict[str, Any]], **overrides: Any) -> Response:
        """Complete ``messages``, retrying a retryable failure before giving up.

        A reasoning trace is taken from the reply's own field when the provider
        returns one (Claude's extended thinking, DeepSeek-R1), otherwise split
        off the text; OpenAI does not return its trace, only its token count.
        """
        from litellm import completion

        params = self.completion_params(messages, **overrides)
        last_error, last_status = "", 502
        for attempt in range(1, self.max_retries + 1):
            try:
                response = completion(**params)
                choices = getattr(response, "choices", None) or []
                if not choices:
                    raise RuntimeError("the provider returned no choices")
            except Exception as exc:  # litellm raises a provider-specific tree
                last_error = f"{type(exc).__name__}: {exc}"
                last_status = error_status(exc)
                if not is_retryable(last_status):
                    break
                if attempt < self.max_retries:
                    self._wait(attempt)
                continue

            choice = choices[0]
            message = choice.message
            text = coerce_response_text(getattr(message, "content", None))
            reasoning = reasoning_text(message)
            if not reasoning:
                reasoning, text = split_thinking(text)
            usage = getattr(response, "usage", None)
            return Response(
                text=text.strip(),
                reasoning=reasoning,
                status=200,
                usage={
                    "input_tokens": getattr(usage, "prompt_tokens", 0) or 0,
                    "output_tokens": getattr(usage, "completion_tokens", 0) or 0,
                    "reasoning_tokens": _reasoning_tokens(response),
                    "reasoning_chars": len(reasoning),
                },
                finish_reason=getattr(choice, "finish_reason", None),
            )
        return Response(text=last_error, reasoning="", status=last_status, usage={})


def _reasoning_tokens(response: Any) -> int | None:
    """``usage.completion_tokens_details.reasoning_tokens``, or ``None``.

    The same as DeepRetro's ``reasoning_token_count``, which lives in a module
    that imports litellm at load time; this one does not need it.

    >>> from types import SimpleNamespace as NS
    >>> _reasoning_tokens(NS(usage=NS(completion_tokens_details=NS(reasoning_tokens=7))))
    7
    >>> _reasoning_tokens(NS(usage=None)) is None
    True
    """
    details = getattr(getattr(response, "usage", None), "completion_tokens_details", None)
    count = getattr(details, "reasoning_tokens", None)
    return count if isinstance(count, int) else None
