# Copied from DeepRetro: deepretro/utils/llm.py
# Commit bf9acf0 (2026-10-30). Import paths rewritten, plus local edits
# listed in DEEPRETRO.md ("Edits since the copy"). Record any new edit there.
"""LLM-based single-step retrosynthesis helpers.

This module calls chat-completion LLMs through LiteLLM, parses tagged model
responses, and filters candidate precursor pathways. Provider-specific model
normalization lives in ``chemberta4.deepretro.llm_helpers`` and provider-specific
prompt/call/parse behavior lives in ``chemberta4.deepretro.llm_interface`` so the
public pipeline stays focused on the retrosynthesis workflow.
"""

from __future__ import annotations

import ast
import json
import os
from datetime import datetime, timezone
from typing import Any, cast

import litellm
import structlog
from dotenv import load_dotenv

from chemberta4.deepretro.hallucination_checker import calculate_hallucination_score
from chemberta4.deepretro.stability_checker import check_molecule_stability
from chemberta4.deepretro.llm_helpers import (
    ChatMessage,
    Pathway,
    PromptMode,
    Sampling,
    ThinkingEffort,
    is_enabled,
    resolve_model_selection,
)
from chemberta4.deepretro.llm_interface import (
    LLMRequest,
    build_addon_prompt as build_addon_prompt,
    create_llm_interface,
    parse_cot_response as interface_parse_cot_response,
)
from chemberta4.deepretro.llm_trace import include_reasoning_in_langfuse_output
from chemberta4.deepretro.utils_molecule import validity_check
from chemberta4.evaluation.backends.base import usage_fields

load_dotenv()

# litellm.success_callback = ["langfuse"]
litellm.callbacks = ["langfuse_otel"]
include_reasoning_in_langfuse_output()  # the callback drops reasoning_content otherwise
os.environ["OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT"] = "false"  # no raw_gen_ai_request spans
litellm.drop_params = True

logger = structlog.get_logger(__name__)

TEMPERATURE_STEP = 0.1
FALLBACK_MODEL = "claude-opus-4-6"
STABLE_ASSESSMENTS = {"Likely stable", "Moderately stable"}
HALLUCINATION_SEVERITIES = {"low", "medium"}


def obtain_prompt(
    model: str,
    prompt_mode: PromptMode | None = None,
) -> tuple[str, str, int]:
    """Select the prompt pair and default output-token limit for a model.

    Parameters
    ----------
    model : str
        Model identifier, optionally with ``:adv``.
    prompt_mode : {"standard", "advanced"}, optional
        Explicit prompt-mode override. When omitted, ``:adv`` is honored.

    Returns
    -------
    tuple[str, str, int]
        System prompt, user prompt, and default output-token limit.

    Examples
    --------
    >>> _, _, max_tokens = obtain_prompt("openai/gpt-4o-mini")
    >>> max_tokens
    16384
    """
    return create_llm_interface(model, prompt_mode=prompt_mode).obtain_prompt()


def build_messages(
    molecule: str,
    model: str,
    addon: str = "",
    messages: list[ChatMessage] | None = None,
    prompt_mode: PromptMode | None = None,
) -> list[ChatMessage]:
    """Return caller-provided messages or build the default prompt pair.

    Parameters
    ----------
    molecule : str
        Target molecule SMILES.
    model : str
        LiteLLM model identifier used for prompt selection.
    addon : str, optional
        Additional context appended to the prompt.
    messages : list[ChatMessage], optional
        Caller-provided messages. When provided, these are returned unchanged.
    prompt_mode : {"standard", "advanced"}, optional
        Prompt-mode override.

    Returns
    -------
    list[ChatMessage]
        Chat messages ready for ``litellm.completion``.

    Examples
    --------
    >>> messages = build_messages("CCO", "openai/gpt-4o-mini")
    >>> [message["role"] for message in messages]
    ['system', 'user']
    >>> custom = [{"role": "user", "content": "Reply OK"}]
    >>> build_messages("CCO", "openai/gpt-4o-mini", messages=custom) is custom
    True
    """
    request = LLMRequest(
        molecule=molecule,
        model=model,
        messages=messages,
        prompt_mode=prompt_mode,
    )
    built_messages = create_llm_interface(
        model, prompt_mode=prompt_mode
    ).build_messages(request)
    if messages is not None or not addon:
        return built_messages
    return [
        built_messages[0],
        {"role": "user", "content": f"{built_messages[1]['content']}\n\n{addon}"},
    ]


def call_LLM(
    molecule: str,
    model: str = "claude-opus-4-6",
    temperature: float | None = None,
    messages: list[ChatMessage] | None = None,
    prompt_mode: PromptMode | None = None,
    enable_thinking: bool = True,
    thinking_effort: ThinkingEffort | None = None,
    max_output_tokens: int | None = None,
    usage: dict[str, Any] | None = None,
    sampling: Sampling | None = None,
) -> tuple[int, str]:
    """Call an LLM for single-step retrosynthesis.

    Parameters
    ----------
    molecule : str
        Target molecule SMILES.
    model : str, optional
        LiteLLM model identifier, optionally with ``:adv``.
    temperature : float, optional
        Sampling temperature. ``None``: the model's table value.
    messages : list[ChatMessage], optional
        Explicit chat messages. When provided, default prompt construction is
        skipped.
    prompt_mode : {"standard", "advanced"}, optional
        Prompt-mode override.
    enable_thinking : bool, optional
        Whether provider-supported reasoning controls should be sent.
    thinking_effort : {"low", "medium", "high", "xhigh", "max"}, optional
        Reasoning effort; required with thinking on.
    max_output_tokens : int, optional
        Output token override. Defaults to the selected prompt configuration.
    usage : dict, optional
        When given, updated in place with the call's token counts
        (``input_tokens``, ``output_tokens``, ``reasoning_tokens``,
        ``reasoning_chars``) and ``stop_reason``. The return value is unchanged.
    sampling : Sampling, optional
        Command-line sampling; wins over ``temperature`` and the table.

    Returns
    -------
    tuple[int, str]
        ``(status_code, response_text)``. ``400`` indicates the API call failed
        after retries.

    Examples
    --------
    >>> status, response_text = call_LLM(  # doctest: +SKIP
    ...     "CCO",
    ...     model="openai/gpt-4o-mini",
    ...     max_output_tokens=1024,
    ... )
    >>> isinstance(status, int) and isinstance(response_text, str)  # doctest: +SKIP
    True
    """
    interface = create_llm_interface(model, prompt_mode=prompt_mode)
    request = LLMRequest(
        molecule=molecule,
        model=model,
        messages=messages,
        temperature=temperature,
        prompt_mode=prompt_mode,
        enable_thinking=enable_thinking,
        thinking_effort=thinking_effort,
        max_output_tokens=max_output_tokens,
        sampling=sampling,
    )
    response = interface.call(request)
    if usage is not None:
        usage.update(response.usage)
        usage["stop_reason"] = response.stop_reason
    return response.status_code, response.text


def parse_cot_response(response_text: str) -> tuple[int, list[str], str]:
    """Parse Claude-style ``<cot>`` output with a JSON payload.

    Parameters
    ----------
    response_text : str
        Raw model response containing ``<cot>`` thinking content and either a
        ``<json>`` payload or a fenced/raw JSON payload after ``</cot>``.

    Returns
    -------
    tuple[int, list[str], str]
        Status code, extracted thinking steps, and JSON payload.

    Examples
    --------
    >>> text = "<cot><thinking>step</thinking></cot><json>{}</json>"
    >>> parse_cot_response(text)
    (200, ['step'], '{}')
    >>> parse_cot_response('<cot><thinking>x</thinking></cot>```json\\n{}\\n```')
    (200, ['x'], '{}')
    """
    return interface_parse_cot_response(response_text)


def parse_openai_response(response_text: str) -> tuple[int, list[str], str]:
    """Parse OpenAI output into JSON payload content.

    Parameters
    ----------
    response_text : str
        OpenAI response text containing tagged, fenced, or raw JSON.

    Returns
    -------
    tuple[int, list[str], str]
        Status code, empty thinking-step list, and JSON payload.

    Examples
    --------
    >>> parse_openai_response('<json>{"data": []}</json>')
    (200, [], '{"data": []}')
    """
    return create_llm_interface("openai/gpt-4o-mini").parse_response(response_text)


def parse_deepseek_response(response_text: str) -> tuple[int, list[str], str]:
    """Parse DeepSeek output into optional thinking and JSON payload content.

    Parameters
    ----------
    response_text : str
        DeepSeek response text containing optional ``<think>`` content and JSON.

    Returns
    -------
    tuple[int, list[str], str]
        Status code, optional thinking steps, and JSON payload.

    Examples
    --------
    >>> parse_deepseek_response('<think>step</think><json>{"data": []}</json>')
    (200, ['step'], '{"data": []}')
    """
    return create_llm_interface("deepseek-ai/DeepSeek-R1").parse_response(response_text)


def parse_response(response_text: str, model: str) -> tuple[int, list[str], str]:
    """Parse model output into status, visible thinking steps, and JSON content.

    Parameters
    ----------
    response_text : str
        Raw text returned by the LLM.
    model : str
        Model identifier used for the request.

    Returns
    -------
    tuple[int, list[str], str]
        Status code, visible thinking steps, and JSON payload.

    Examples
    --------
    >>> parse_response('<json>{"data": []}</json>', "openai/gpt-4o-mini")
    (200, [], '{"data": []}')
    """
    interface = create_llm_interface(model)
    try:
        return interface.parse_response(response_text)
    except Exception as exc:
        logger.error(
            "Error parsing LLM response",
            family=interface.selection.family,
            error=str(exc),
        )
        return 505, [], ""


def split_cot_json(response_text: str) -> tuple[int, list[str], str]:
    """Backward-compatible wrapper for parsing Claude-style responses.

    Parameters
    ----------
    response_text : str
        Raw Claude-style response text.

    Returns
    -------
    tuple[int, list[str], str]
        Status code, thinking steps, and JSON payload.

    Examples
    --------
    >>> split_cot_json("<cot><thinking>x</thinking></cot><json>{}</json>")
    (200, ['x'], '{}')
    """
    return parse_cot_response(response_text)


def split_json_openAI(response_text: str) -> tuple[int, str]:
    """Backward-compatible wrapper for parsing OpenAI responses.

    Parameters
    ----------
    response_text : str
        OpenAI response text containing JSON.

    Returns
    -------
    tuple[int, str]
        Status code and JSON payload.

    Examples
    --------
    >>> split_json_openAI('<json>{"data": []}</json>')
    (200, '{"data": []}')
    """
    status, _, json_content = parse_openai_response(response_text)
    return status, json_content


def split_json_deepseek(response_text: str) -> tuple[int, list[str], str]:
    """Backward-compatible wrapper for parsing DeepSeek responses.

    Parameters
    ----------
    response_text : str
        DeepSeek response text containing optional thinking and JSON.

    Returns
    -------
    tuple[int, list[str], str]
        Status code, optional thinking steps, and JSON payload.

    Examples
    --------
    >>> split_json_deepseek('<think>x</think><json>{"data": []}</json>')
    (200, ['x'], '{"data": []}')
    """
    return parse_deepseek_response(response_text)


def split_json_master(response_text: str, model: str) -> tuple[int, list[str], str]:
    """Backward-compatible wrapper for provider-aware response parsing.

    Parameters
    ----------
    response_text : str
        Raw model response text.
    model : str
        Model identifier used to select the parser.

    Returns
    -------
    tuple[int, list[str], str]
        Status code, visible thinking steps, and JSON payload.

    Examples
    --------
    >>> split_json_master('<json>{"data": []}</json>', "openai/gpt-4o-mini")
    (200, [], '{"data": []}')
    """
    return parse_response(response_text, model)


def load_json_lenient(json_content: str) -> Any:
    """Parse strict JSON, falling back to a Python literal.

    Parameters
    ----------
    json_content : str
        JSON or Python-literal text.

    Returns
    -------
    Any
        Parsed value.

    Examples
    --------
    >>> load_json_lenient('{"ok": true}')
    {'ok': True}
    >>> load_json_lenient("{'ok': True}")
    {'ok': True}
    """
    try:
        return json.loads(json_content)
    except ValueError:
        return ast.literal_eval(json_content)


def validate_split_json(
    json_content: str,
) -> tuple[int, list[Pathway], list[str], list[float]]:
    """Parse JSON-like response content into candidate pathways.

    Parameters
    ----------
    json_content : str
        JSON object containing ``data``, ``explanation``, and
        ``confidence_scores``.

    Returns
    -------
    tuple[int, list[Pathway], list[str], list[float]]
        Status code, pathways, explanations, and confidence scores.

    Examples
    --------
    >>> validate_split_json(
    ...     '{"data": [["CCO"]], "explanation": ["demo"], "confidence_scores": [1]}'
    ... )
    (200, [['CCO']], ['demo'], [1.0])

    Strict JSON (``true``/``null``) and a flat list of SMILES, both common
    from small local models, are accepted; a flat list is one pathway.

    >>> validate_split_json(
    ...     '{"data": ["CCO", "CC"], "explanation": ["demo"], '
    ...     '"confidence_scores": [0.5], "valid": true}'
    ... )
    (200, [['CCO', 'CC']], ['demo'], [0.5])
    """
    try:
        result = cast(dict[str, Any], load_json_lenient(json_content))
        pathways = cast(list[Pathway], result["data"])
        if pathways and all(isinstance(item, str) for item in pathways):
            pathways = [cast(Pathway, pathways)]
        explanations = cast(list[str], result["explanation"])
        confidence = [float(value) for value in result["confidence_scores"]]
        return 200, pathways, explanations, confidence
    except Exception as exc:
        logger.error("Error parsing JSON response", error=str(exc))
        return 504, [], [], []


def filter_stable_pathways(pathways: list[Pathway]) -> list[Pathway]:
    """Keep pathways whose molecules pass the heuristic stability checker.

    Parameters
    ----------
    pathways : list[Pathway]
        Candidate precursor pathways.

    Returns
    -------
    list[Pathway]
        Pathways whose molecules are assessed as stable enough to keep.

    Examples
    --------
    >>> filter_stable_pathways([["CCO"]])
    [['CCO']]
    """
    stable_pathways: list[Pathway] = []
    for pathway in pathways:
        if all(
            str(check_molecule_stability(smiles).get("assessment", "Unknown"))
            in STABLE_ASSESSMENTS
            for smiles in pathway
        ):
            stable_pathways.append(pathway)
    return stable_pathways


def filter_hallucination_pathways(
    molecule: str,
    pathways: list[Pathway],
) -> list[Pathway]:
    """Keep pathways with low or medium hallucination severity.

    Parameters
    ----------
    molecule : str
        Target molecule SMILES.
    pathways : list[Pathway]
        Candidate precursor pathways.

    Returns
    -------
    list[Pathway]
        Pathways whose hallucination severity is acceptable.

    Examples
    --------
    >>> filter_hallucination_pathways("CCO", [["CCO"]])
    [['CCO']]
    """
    filtered_pathways: list[Pathway] = []
    for pathway in pathways:
        combined_smiles = ".".join(pathway)
        report = calculate_hallucination_score(combined_smiles, molecule)
        severity = str(report.get("severity", "critical"))
        if severity in HALLUCINATION_SEVERITIES:
            filtered_pathways.append(pathway)
    return filtered_pathways


def filter_metadata_by_pathways(
    retained_pathways: list[Pathway],
    pathways: list[Pathway],
    explanations: list[str],
    confidence: list[float],
) -> tuple[list[Pathway], list[str], list[float]]:
    """Keep explanations and confidence aligned with filtered pathways.

    Parameters
    ----------
    retained_pathways : list[Pathway]
        Filtered pathways to retain.
    pathways : list[Pathway]
        Original pathway order.
    explanations : list[str]
        Original explanations aligned with ``pathways``.
    confidence : list[float]
        Original confidence scores aligned with ``pathways``.

    Returns
    -------
    tuple[list[Pathway], list[str], list[float]]
        Retained pathways with matching explanations and confidence scores.

    Examples
    --------
    >>> filter_metadata_by_pathways([["B"]], [["A"], ["B"]], ["a", "b"], [0.1, 0.9])
    ([['B']], ['b'], [0.9])
    """
    retained_explanations: list[str] = []
    retained_confidence: list[float] = []
    available = list(zip(pathways, explanations, confidence))

    for retained_pathway in retained_pathways:
        for index, (pathway, explanation, score) in enumerate(available):
            if pathway == retained_pathway:
                retained_explanations.append(explanation)
                retained_confidence.append(score)
                available.pop(index)
                break

    return retained_pathways, retained_explanations, retained_confidence


def llm_pipeline(
    molecule: str,
    model: str = "claude-opus-4-6",
    messages: list[ChatMessage] | None = None,
    stability_check: str | bool = "False",
    hallucination_check: str | bool = "False",
    prompt_mode: PromptMode | None = None,
    enable_thinking: bool = True,
    thinking_effort: ThinkingEffort | None = None,
    max_output_tokens: int | None = None,
    trace: list[dict[str, Any]] | None = None,
    sampling: Sampling | None = None,
) -> tuple[list[Pathway], list[str], list[float]]:
    """Run the end-to-end single-step retrosynthesis LLM pipeline.

    Parameters
    ----------
    molecule : str
        Target molecule SMILES.
    model : str, optional
        LiteLLM model identifier, optionally with ``:adv``.
    messages : list[ChatMessage], optional
        Explicit chat messages for the call.
    stability_check : str or bool, optional
        Whether to run the heuristic stability filter.
    hallucination_check : str or bool, optional
        Whether to run the heuristic hallucination filter.
    prompt_mode : {"standard", "advanced"}, optional
        Prompt-mode override.
    enable_thinking : bool, optional
        Whether provider-supported reasoning controls should be sent.
    thinking_effort : {"low", "medium", "high", "xhigh", "max"}, optional
        Reasoning effort; required with thinking on.
    max_output_tokens : int, optional
        Output token override for each LLM call.
    sampling : Sampling, optional
        Command-line sampling. Its ``temperature``, when set, replaces the
        per-attempt schedule; its other fields win over the table's.
    trace : list of dict, optional
        When given, one dict is appended per attempt with ``attempt``,
        ``temperature``, ``model``, ``status`` (the outcome of that attempt: the
        failing status, 204 if every pathway was filtered out, else 200) and ``raw`` (the response
        text, ``None`` if the call produced none), plus ``stop_reason``, the token
        counts of :func:`~chemberta4.evaluation.backends.base.usage_fields` and a
        UTC ``timestamp``. The return value is unchanged.

    Returns
    -------
    tuple[list[Pathway], list[str], list[float]]
        Valid pathways, explanations, and confidence scores.

    Examples
    --------
    >>> pathways, explanations, confidence = llm_pipeline(  # doctest: +SKIP
    ...     "CCO",
    ...     model="openai/gpt-4o-mini",
    ...     max_output_tokens=2048,
    ... )
    >>> isinstance(pathways, list) and isinstance(explanations, list)  # doctest: +SKIP
    True
    """
    run_stability = is_enabled(stability_check)
    run_hallucination = is_enabled(hallucination_check)
    max_attempts = 15 if (run_stability or run_hallucination) else 6

    for attempt in range(max_attempts):
        temperature = round(attempt * TEMPERATURE_STEP, 2)
        if sampling is not None and sampling.temperature is not None:
            temperature = sampling.temperature
        current_model = model
        if resolve_model_selection(model).family == "deepseek" and attempt > 0:
            current_model = FALLBACK_MODEL
        interface = create_llm_interface(current_model, prompt_mode=prompt_mode)

        response = interface.call(
            LLMRequest(
                molecule=molecule,
                model=current_model,
                messages=messages,
                temperature=temperature,
                prompt_mode=prompt_mode,
                enable_thinking=enable_thinking,
                thinking_effort=thinking_effort,
                max_output_tokens=max_output_tokens,
                sampling=sampling,
            )
        )
        status = response.status_code
        response_text = response.text
        entry: dict[str, Any] = {
            "attempt": attempt,
            "temperature": temperature,
            "model": current_model,
            "status": status,
            "raw": response_text,
            "stop_reason": response.stop_reason,
            **usage_fields(response.usage),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        if trace is not None:
            trace.append(entry)
        if status != 200:
            logger.warning("LLM call failed", status_code=status)
            continue

        status, _, json_content = interface.parse_response(response_text)
        entry["status"] = status
        if status != 200:
            logger.warning("Response parsing failed", status_code=status)
            continue

        status, res_molecules, res_explanations, res_confidence = validate_split_json(
            json_content
        )
        entry["status"] = status
        if status != 200:
            logger.warning("JSON validation failed", status_code=status)
            continue

        output_pathways, output_explanations, output_confidence = validity_check(
            molecule,
            res_molecules,
            res_explanations,
            res_confidence,
        )

        if run_stability and output_pathways:
            previous_pathways = output_pathways
            output_pathways = filter_stable_pathways(previous_pathways)
            output_pathways, output_explanations, output_confidence = (
                filter_metadata_by_pathways(
                    output_pathways,
                    previous_pathways,
                    output_explanations,
                    output_confidence,
                )
            )

        if run_hallucination and output_pathways:
            previous_pathways = output_pathways
            output_pathways = filter_hallucination_pathways(molecule, previous_pathways)
            output_pathways, output_explanations, output_confidence = (
                filter_metadata_by_pathways(
                    output_pathways,
                    previous_pathways,
                    output_explanations,
                    output_confidence,
                )
            )

        if not output_pathways:
            entry["status"] = 204  # parsed, but every pathway was filtered out
        if output_pathways:
            logger.info(
                "Pipeline succeeded",
                pathways=len(output_pathways),
                explanations=len(output_explanations),
            )
            return output_pathways, output_explanations, output_confidence

    return [], [], []
