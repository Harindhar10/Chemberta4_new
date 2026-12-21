"""Model backends, and the one function that picks between them.

A ``hosted_vllm/`` model id goes to the vLLM server backend; any other id is a
hosted API reached through litellm (OpenAI, Anthropic, Gemini, ...). The tasks
only ever see :class:`~chemberta4.evaluation.backends.base.ModelBackend`.

Both backends are imported lazily, so importing this package does not need
litellm.
"""

from __future__ import annotations

from typing import Any

from chemberta4.evaluation.backends.base import ModelBackend, Response

__all__ = ["ModelBackend", "Response", "create_backend", "is_local_model"]


def is_local_model(model: str) -> bool:
    """Whether ``model`` is served by vLLM rather than a hosted API.

    >>> is_local_model("hosted_vllm/Qwen/Qwen3-8B"), is_local_model("gpt-4o-2024-08-06")
    (True, False)
    >>> is_local_model("HOSTED_VLLM/Qwen/Qwen3-8B")
    True
    """
    return str(model).lower().startswith("hosted_vllm/")


def create_backend(model: str, **kwargs: Any) -> ModelBackend:
    """The backend for ``model``, configured with ``kwargs``.

    The keyword arguments are the ones both backends share: ``temperature``,
    ``max_output_tokens``, ``enable_thinking``, ``thinking_effort``,
    ``max_retries``, ``retry_wait_s`` and ``metadata``.

    >>> type(create_backend("gpt-4o-2024-08-06")).__name__
    'ClosedSourceBackend'
    """
    if not model or not str(model).strip():
        raise ValueError("a model id is required")
    if is_local_model(model):
        from chemberta4.evaluation.backends.vllm_server import VLLMServerBackend

        return VLLMServerBackend(model, **kwargs)
    from chemberta4.evaluation.backends.closed_source import ClosedSourceBackend

    return ClosedSourceBackend(model, **kwargs)
