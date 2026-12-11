"""Thinking and sampling settings for each model we evaluate, from the vendors' docs.

One table, read by every request builder: the copied DeepRetro
:func:`~chemberta4.deepretro.llm_helpers.build_completion_params` (retrosynthesis
and every vLLM model) and the Claude/GPT backends in
:mod:`chemberta4.evaluation.backends.closed` (MoleculeNet and ChemLLMBench).
Before this table each of them guessed from name prefixes, and they disagreed.

Precedence, field by field: a value given on the command line, then the table,
then the task's own default. Retrosynthesis ``pipeline``/``autosolve`` modes
keep DeepRetro's per-attempt temperature schedule in place of the table's
temperature, unless ``--temperature`` is given.

Nothing is guessed. A model missing from :data:`PROFILES`, an effort level its
vendor does not document, ``--thinking`` without ``--thinking-effort``, or a
sampling flag for a model that rejects sampling parameters, is an error raised
before any request goes out. To evaluate a new model, add an entry here, checked
against the page named in its ``source``.

Effort names are the vendor's own (``xhigh`` stays ``xhigh``); there is no
mapping between scales.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields, replace
from typing import Any, Literal, get_args

ThinkingEffort = Literal["low", "medium", "high", "xhigh", "max"]
Provider = Literal["openai", "anthropic", "local"]

#: Provider prefix of a model id, as LiteLLM and our CLI spell it.
PREFIX_PROVIDER: dict[str, Provider] = {
    "openai/": "openai",
    "anthropic/": "anthropic",
    "hosted_vllm/": "local",
}


def effort_choices() -> tuple[str, ...]:
    """Every effort level any vendor uses, for ``--thinking-effort``.

    >>> effort_choices()
    ('low', 'medium', 'high', 'xhigh', 'max')
    """
    return get_args(ThinkingEffort)


@dataclass(frozen=True)
class Sampling:
    """Sampling parameters. ``None`` means not set here (and, at the end, not sent)."""

    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    min_p: float | None = None
    presence_penalty: float | None = None

    def over(self, base: "Sampling") -> "Sampling":
        """These values where set, ``base`` elsewhere.

        >>> Sampling(top_p=0.5).over(Sampling(temperature=0.7, top_p=0.8))
        Sampling(temperature=0.7, top_p=0.5, top_k=None, min_p=None, presence_penalty=None)
        """
        return replace(base, **self.as_dict())

    def as_dict(self) -> dict[str, Any]:
        """The fields that are set.

        >>> Sampling(temperature=1.0, top_k=20).as_dict()
        {'temperature': 1.0, 'top_k': 20}
        """
        return {
            f.name: getattr(self, f.name)
            for f in fields(self)
            if getattr(self, f.name) is not None
        }


@dataclass(frozen=True)
class ModelProfile:
    """What a model's vendor documents about its thinking and sampling controls.

    Attributes
    ----------
    provider:
        ``openai`` and ``anthropic`` are called through their APIs, ``local``
        through a vLLM server (``chat_template_kwargs``).
    efforts:
        Documented effort levels, in the vendor's spelling. Empty for a model
        with no thinking mode, for which ``--thinking`` is an error.
    source:
        The official page this entry was checked against.
    off_effort:
        ``reasoning_effort`` that turns thinking off, when the API needs one
        (OpenAI reasoning models reason at ``medium`` when it is omitted).
        ``None``: thinking off is expressed another way (Anthropic
        ``thinking: disabled``, a local chat template's ``enable_thinking``).
    accepts_sampling:
        ``False``: never send temperature, top_p or the like, and refuse the
        matching command-line flags.
    thinking_sampling, non_thinking_sampling:
        Recommended sampling with thinking on and off.
    """

    provider: Provider
    efforts: tuple[ThinkingEffort, ...]
    source: str
    off_effort: str | None = None
    accepts_sampling: bool = True
    thinking_sampling: Sampling = field(default_factory=Sampling)
    non_thinking_sampling: Sampling = field(default_factory=Sampling)

    def sampling(self, thinking: bool) -> Sampling:
        """The recommended sampling for the thinking mode."""
        return self.thinking_sampling if thinking else self.non_thinking_sampling


#: Keyed by model id without its provider prefix, lower-case.
PROFILES: dict[str, ModelProfile] = {
    "gpt-6-luna": ModelProfile(
        provider="openai",
        efforts=("low", "medium", "high", "xhigh", "max"),
        off_effort="none",
        # TODO: OpenAI's GPT-6 guide says temperature and top_p are accepted with
        # reasoning_effort "none" ("When reasoning effort is not `none`, remove
        # `temperature`, `top_p`, and `top_logprobs`"). accepts_sampling would
        # need to depend on the thinking mode to allow that; until then no
        # sampling parameter is sent to gpt-6-luna in either mode.
        accepts_sampling=False,
        source="https://developers.openai.com/api/docs/models/gpt-6-luna",
    ),
    "claude-sonnet-5-5": ModelProfile(
        provider="anthropic",
        efforts=("low", "medium", "high", "xhigh", "max"),
        # Current Claude models reject a temperature.
        accepts_sampling=False,
        source="https://platform.claude.com/docs/en/build-with-claude/effort",
    ),
    "claude-opus-5-5": ModelProfile(
        provider="anthropic",
        efforts=("low", "medium", "high", "xhigh", "max"),
        accepts_sampling=False,
        source="https://platform.claude.com/docs/en/build-with-claude/effort",
    ),
    "qwen/qwen3.8-27b": ModelProfile(
        provider="local",
        # Read by the chat template; an unknown level falls back to xhigh silently.
        efforts=("low", "medium", "xhigh"),
        thinking_sampling=Sampling(temperature=1.0, top_p=0.95, top_k=20, min_p=0.0),
        non_thinking_sampling=Sampling(
            temperature=0.7, top_p=0.8, top_k=20, presence_penalty=1.5
        ),
        source="https://huggingface.co/Qwen/Qwen3.8-27B",
    ),
    "deepseek-ai/deepseek-v4-flash-0731": ModelProfile(
        provider="local",
        # The card recommends a 384K output budget for high and max; that is a
        # cost decision, left to --max-output-tokens.
        efforts=("low", "high", "max"),
        # The card gives one setting for both modes; top_p 0.95 is its value for
        # agentic use only.
        thinking_sampling=Sampling(temperature=1.0, top_p=1.0),
        non_thinking_sampling=Sampling(temperature=1.0, top_p=1.0),
        source="https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731",
    ),
    # A model without a thinking mode: no efforts, only non-thinking sampling.
    "allenai/olmo-3-7b-instruct": ModelProfile(
        provider="local",
        efforts=(),
        non_thinking_sampling=Sampling(temperature=0.6, top_p=0.95),
        source="https://huggingface.co/allenai/Olmo-3-7B-Instruct",
    ),
}


def split_provider(model: str) -> tuple[Provider | None, str]:
    """The provider named by ``model``'s prefix (or ``None``) and the bare id.

    >>> split_provider("hosted_vllm/Qwen/Qwen3.8-27B")
    ('local', 'Qwen/Qwen3.8-27B')
    >>> split_provider("claude-opus-5-5")
    (None, 'claude-opus-5-5')
    """
    for prefix, provider in PREFIX_PROVIDER.items():
        if model.startswith(prefix):
            return provider, model[len(prefix):]
    return None, model


def profile_for(model: str) -> ModelProfile:
    """The table entry for ``model``; an unknown model is an error.

    >>> profile_for("openai/gpt-6-luna").efforts
    ('low', 'medium', 'high', 'xhigh', 'max')
    >>> profile_for("hosted_vllm/deepseek-ai/DeepSeek-V4-Flash-0731").provider
    'local'
    >>> profile_for("openai/gpt-4o-mini")
    Traceback (most recent call last):
    ...
    ValueError: no profile for 'openai/gpt-4o-mini'; add one to PROFILES in chemberta4/model_profiles.py (known: ...)
    """
    base = model[: -len(":adv")] if model.endswith(":adv") else model
    provider, bare = split_provider(base)
    profile = PROFILES.get(bare.lower())
    if profile is None or (provider is not None and provider != profile.provider):
        raise ValueError(
            f"no profile for {model!r}; add one to PROFILES in "
            f"chemberta4/model_profiles.py (known: {', '.join(sorted(PROFILES))})"
        )
    return profile


def resolve_sampling(model: str, thinking: bool, cli: Sampling | None = None) -> Sampling:
    """The sampling to send: ``cli`` values where given, the table's elsewhere.

    >>> resolve_sampling("hosted_vllm/Qwen/Qwen3.8-27B", False, Sampling(temperature=0.0))
    Sampling(temperature=0.0, top_p=0.8, top_k=20, min_p=None, presence_penalty=1.5)
    >>> resolve_sampling("openai/gpt-6-luna", True).as_dict()
    {}
    """
    return (cli or Sampling()).over(profile_for(model).sampling(thinking))


def resolve_effort(
    model: str,
    thinking: bool,
    effort: str | None,
    *,
    sampling: Sampling | None = None,
) -> str | None:
    """Check a run's settings against the table; return the effort to send.

    Called once, before any request. ``sampling`` holds the command-line
    sampling flags. With thinking off the effort is ignored and ``None`` returned.

    >>> resolve_effort("openai/gpt-6-luna", True, "max")
    'max'
    >>> resolve_effort("openai/gpt-6-luna", False, "max") is None
    True
    >>> resolve_effort("hosted_vllm/Qwen/Qwen3.8-27B", True, "high")
    Traceback (most recent call last):
    ...
    ValueError: hosted_vllm/Qwen/Qwen3.8-27B has no thinking effort 'high'; use one of: low, medium, xhigh
    >>> resolve_effort("anthropic/claude-sonnet-5-5", True, None)
    Traceback (most recent call last):
    ...
    ValueError: --thinking needs --thinking-effort; anthropic/claude-sonnet-5-5 accepts: low, medium, high, xhigh, max
    >>> resolve_effort("anthropic/claude-sonnet-5-5", False, None, sampling=Sampling(temperature=0.0))
    Traceback (most recent call last):
    ...
    ValueError: anthropic/claude-sonnet-5-5 rejects sampling parameters; leave --temperature unset
    >>> resolve_effort("hosted_vllm/allenai/Olmo-3-7B-Instruct", True, "low")
    Traceback (most recent call last):
    ...
    ValueError: hosted_vllm/allenai/Olmo-3-7B-Instruct has no thinking mode; drop --thinking
    """
    profile = profile_for(model)
    given = (sampling or Sampling()).as_dict()
    if given and not profile.accepts_sampling:
        flags = ", ".join(f"--{k.replace('_', '-')}" for k in given)
        raise ValueError(f"{model} rejects sampling parameters; leave {flags} unset")
    if not thinking:
        return None
    if not profile.efforts:
        raise ValueError(f"{model} has no thinking mode; drop --thinking")
    accepted = ", ".join(profile.efforts)
    if effort is None:
        raise ValueError(f"--thinking needs --thinking-effort; {model} accepts: {accepted}")
    if effort not in profile.efforts:
        raise ValueError(f"{model} has no thinking effort {effort!r}; use one of: {accepted}")
    return effort
