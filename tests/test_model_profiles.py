"""Tests for the per-model thinking and sampling table.

What matters here:

- every entry names the page it was checked against, and its efforts are ones
  the CLI offers;
- an unknown model, ``--thinking`` without an effort, an undocumented effort,
  ``--thinking`` on a model without a thinking mode, and a sampling flag for a
  model that rejects sampling all fail before a request is built;
- precedence, field by field: command line, then the caller's temperature
  (DeepRetro's retry schedule), then the table;
- the request bodies for each provider carry what the table says.
"""

from __future__ import annotations

import pytest

from chemberta4.deepretro.llm_helpers import build_completion_params
from chemberta4.model_profiles import (
    PROFILES,
    Sampling,
    effort_choices,
    profile_for,
    resolve_effort,
    resolve_sampling,
)

MESSAGES = [{"role": "user", "content": "Reply OK"}]
QWEN = "hosted_vllm/Qwen/Qwen3.8-27B"
DEEPSEEK = "hosted_vllm/deepseek-ai/DeepSeek-V4-Flash-0731"
OLMO = "hosted_vllm/allenai/Olmo-3-7B-Instruct"


@pytest.mark.parametrize("key", sorted(PROFILES))
def test_every_entry_is_sourced_and_uses_known_efforts(key: str) -> None:
    profile = PROFILES[key]
    assert profile.source.startswith("https://")
    assert set(profile.efforts) <= set(effort_choices())
    assert key == key.lower(), "keys are looked up lower-case"


def test_lookup_strips_the_provider_prefix_and_checks_it() -> None:
    assert profile_for("openai/gpt-6-luna") is PROFILES["gpt-6-luna"]
    assert profile_for(QWEN) is PROFILES["qwen/qwen3.8-27b"]
    with pytest.raises(ValueError, match="no profile"):
        profile_for("anthropic/gpt-6-luna")  # right name, wrong provider
    with pytest.raises(ValueError, match="no profile"):
        profile_for("hosted_vllm/Qwen/Qwen3-8B")


@pytest.mark.parametrize("model", ["openai/gpt-6-luna", "anthropic/claude-opus-5-5", QWEN, DEEPSEEK])
def test_thinking_needs_an_effort(model: str) -> None:
    with pytest.raises(ValueError, match="needs --thinking-effort"):
        resolve_effort(model, True, None)


def test_efforts_are_checked_per_model() -> None:
    assert resolve_effort("openai/gpt-6-luna", True, "max") == "max"
    assert resolve_effort(DEEPSEEK, True, "low") == "low"
    with pytest.raises(ValueError, match="no thinking effort 'medium'"):
        resolve_effort(DEEPSEEK, True, "medium")
    with pytest.raises(ValueError, match="no thinking mode"):
        resolve_effort(OLMO, True, "low")
    assert resolve_effort(OLMO, False, None) is None


def test_sampling_flags_refused_where_the_model_rejects_them() -> None:
    with pytest.raises(ValueError, match="--top-p"):
        resolve_effort("openai/gpt-6-luna", False, None, sampling=Sampling(top_p=0.9))
    assert resolve_effort(QWEN, False, None, sampling=Sampling(top_p=0.9)) is None


def test_command_line_sampling_wins_field_by_field() -> None:
    assert resolve_sampling(QWEN, True) == PROFILES["qwen/qwen3.8-27b"].thinking_sampling
    sent = resolve_sampling(QWEN, False, Sampling(temperature=0.0, top_k=5))
    assert (sent.temperature, sent.top_k, sent.top_p) == (0.0, 5, 0.8)


def test_request_bodies_follow_the_table() -> None:
    luna = build_completion_params("openai/gpt-6-luna", MESSAGES, 64, thinking_effort="max")
    assert luna["reasoning_effort"] == "max" and "temperature" not in luna

    claude = build_completion_params(
        "anthropic/claude-sonnet-5-5", MESSAGES, 64, thinking_effort="high"
    )
    assert claude["reasoning_effort"] == "high" and "temperature" not in claude

    qwen = build_completion_params(QWEN, MESSAGES, 64, thinking_effort="xhigh")
    assert qwen["extra_body"]["chat_template_kwargs"]["reasoning_effort"] == "xhigh"
    assert (qwen["temperature"], qwen["top_p"], qwen["extra_body"]["top_k"]) == (1.0, 0.95, 20)

    deepseek = build_completion_params(DEEPSEEK, MESSAGES, 64, thinking_effort="low")
    assert deepseek["extra_body"]["chat_template_kwargs"] == {
        "enable_thinking": True, "thinking": True, "reasoning_effort": "low"
    }
    assert (deepseek["temperature"], deepseek["top_p"]) == (1.0, 1.0)

    olmo = build_completion_params(OLMO, MESSAGES, 64, enable_thinking=False)
    assert (olmo["temperature"], olmo["top_p"]) == (0.6, 0.95)
    assert "reasoning_effort" not in olmo["extra_body"]["chat_template_kwargs"]


def test_caller_temperature_sits_between_command_line_and_table() -> None:
    # DeepRetro's retry schedule passes its own temperature.
    scheduled = build_completion_params(QWEN, MESSAGES, 64, 0.3, enable_thinking=False)
    assert scheduled["temperature"] == 0.3
    fixed = build_completion_params(
        QWEN, MESSAGES, 64, 0.3, enable_thinking=False, sampling=Sampling(temperature=0.0)
    )
    assert fixed["temperature"] == 0.0
    # A model that rejects sampling gets no temperature, even from the schedule.
    assert "temperature" not in build_completion_params(
        "openai/gpt-6-luna", MESSAGES, 64, 0.3, enable_thinking=False
    )
