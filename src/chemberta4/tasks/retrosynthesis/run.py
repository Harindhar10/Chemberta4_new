"""Run single-step retrosynthesis against a vLLM-served model.

Two modes, which answer different questions.

``raw``
    One completion per molecule. The response text is stored as it arrives and
    parsed at scoring time. This measures the model on its own.

``pipeline``
    One ``llm_pipeline`` per molecule: temperature retries when a response does
    not parse, ``validity_check`` on every proposed SMILES, and the optional
    stability and hallucination filters. This measures what DeepRetro would
    actually hand to its multi-step search, so it is the number to quote for
    the system rather than the model.

``autosolve``
    DeepRetro's depth-1 loop (``AutoSolver``): AiZynthFinder first, the LLM as
    fallback. The stability and hallucination checks default to **on**, as in
    ``AutoSolver``. The LLM half differs from ``pipeline`` in four ways, all taken
    from ``AutoSolver``: the target is canonicalized before the prompt; the
    hallucination gate runs once after the retry loop and *ranks* pathways instead of
    dropping them; the answer is capped at the first ``top_k`` pathways; and when AZ
    solves a target its top route is the answer and the LLM's is not used. See
    :mod:`chemberta4.tasks.retrosynthesis.autosolve`. The AZ half and the three
    scored views (hybrid, az, llm) are in :mod:`chemberta4.cli`.

``--prompt ether0`` swaps DeepRetro's prompt for the one futurehouse/ether0 was
trained on, which asks for a single reaction SMILES. Use it to give ether0 a
fair run. Its answer parses to one proposal, so only top-1 means anything there.

Generation is resumable; see :mod:`chemberta4.evaluation.runner`.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from chemberta4.evaluation.backends.base import usage_fields
from chemberta4.model_profiles import Sampling

ETHER0_RETRO_PROMPT = (
    "Suggest a commercially feasible one-step route to synthesize {smiles}. "
    "Answer with reaction smiles format "
    "(e.g., CC=O.O=C1CCC1Cl>[Mg2+].CCOCC>CC(O)C1CCC1=O)"
)

MODES = ("raw", "pipeline", "autosolve")
PROMPTS = ("deepretro", "ether0")


def ether0_messages(smiles: str) -> list[dict[str, str]]:
    """Chat messages asking ether0 for a one-step synthesis of ``smiles``.

    Examples
    --------
    >>> ether0_messages("CCO")[0]["role"]
    'user'
    >>> "CCO" in ether0_messages("CCO")[0]["content"]
    True
    """
    return [{"role": "user", "content": ETHER0_RETRO_PROMPT.format(smiles=smiles)}]


def prompt_messages(prompt: str, smiles: str) -> list[dict[str, str]] | None:
    """Explicit messages for ``prompt``, or ``None`` to use DeepRetro's own.

    Examples
    --------
    >>> prompt_messages("deepretro", "CCO") is None
    True
    >>> len(prompt_messages("ether0", "CCO"))
    1
    """
    return ether0_messages(smiles) if prompt == "ether0" else None


def generate_one(
    row: Any,
    mol_no: int,
    *,
    model: str,
    mode: str = "raw",
    prompt: str = "deepretro",
    thinking: bool = False,
    thinking_effort: str | None = None,
    max_output_tokens: int = 1024,
    stability_check: bool = False,
    hallucination_check: bool = False,
    top_k: int = 3,
    sampling: Sampling | None = None,
) -> dict[str, Any]:
    """Run one molecule and return its record.

    Imported lazily because the copied LLM modules pull in litellm, rdkit and
    structlog; a ``--help`` or a data-preparation run should not pay for that.
    ``top_k`` caps the proposals in ``autosolve`` mode only. ``sampling`` holds
    the command-line sampling flags; unset fields take the model's recommended
    values (:mod:`chemberta4.model_profiles`).

    Every record carries a UTC ``timestamp`` and the token counts of
    :func:`~chemberta4.evaluation.backends.base.usage_fields` (``input_tokens``,
    ``output_tokens``, ``reasoning_tokens``, ``total_tokens``, ...). In ``pipeline``
    and ``autosolve`` they are summed over all attempts (:func:`sum_usage`).

    ``raw`` records carry ``raw`` (the response text) and ``stop_reason``.
    ``pipeline`` and ``autosolve`` records carry the parsed ``proposals`` plus, for
    tracing:

    ``attempts``
        One entry per ``llm_pipeline`` try (``attempt``, ``temperature``, ``model``,
        ``status``, ``raw``, ``stop_reason``, token counts, ``timestamp``), including
        the failed retries.
    ``explanations``, ``confidence``
        As ``llm_pipeline`` returned them, aligned with its pathways.
    ``llm_pathways`` (``autosolve`` only)
        Those pathways before canonicalization, ranking and the ``top_k`` cap, which
        reorder and drop, so ``explanations`` and ``confidence`` do not line up with
        ``proposals``.
    """
    from chemberta4.deepretro.llm import build_messages, call_LLM, llm_pipeline

    smiles = row["input"]
    messages = prompt_messages(prompt, smiles)
    record = {
        "mol_no": mol_no,
        "model_id": model,
        "thinking": thinking,
        "thinking_effort": thinking_effort if thinking else None,
        "mode": mode,
        "prompt": prompt,
        "stability_check": stability_check,
        "hallucination_check": hallucination_check,
        "input": smiles,
        "ground_truth": row["output"],
        # The prompt as sent: ``messages`` if given, else DeepRetro's default pair.
        "messages": build_messages(smiles, model, messages=messages),
    }


    if mode == "raw":
        # No caller temperature: the command line's, else the model's recommended
        # one (DeepRetro's own setting for this evaluation was 1.0).
        usage: dict[str, Any] = {}
        status, text = call_LLM(
            smiles,
            model=model,
            messages=messages,
            enable_thinking=thinking,
            thinking_effort=thinking_effort,
            max_output_tokens=max_output_tokens,
            usage=usage,
            sampling=sampling,
        )
        return {
            **record,
            "call_status": status,
            "raw": text,
            "stop_reason": usage.get("stop_reason"),
            **usage_fields(usage),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

    if mode == "autosolve":
        from chemberta4.deepretro.utils_molecule import canonicalize
        from chemberta4.tasks.retrosynthesis.autosolve import (
            canonicalize_pathways,
            rank_hallucination,
        )

        # AutoSolver rewrites the target canonically before anything else, so the
        # prompt, the validity check and the gate all see one spelling. The record
        # keeps ``input`` as given, so scoring and the dataset join do not change.
        target = canonicalize(smiles.strip())
        messages = prompt_messages(prompt, target)
        record["messages"] = build_messages(target, model, messages=messages)
        # AutoSolver keeps the hallucination gate out of the retry loop: a rejection
        # there cannot trigger another attempt. So the loop gets validity and
        # stability only, and the gate runs once on what comes back.
        attempts: list[dict[str, Any]] = []
        pathways, explanations, confidence = llm_pipeline(
            target,
            model=model,
            messages=messages,
            enable_thinking=thinking,
            thinking_effort=thinking_effort,
            max_output_tokens=max_output_tokens,
            stability_check=stability_check,
            hallucination_check=False,
            trace=attempts,
            sampling=sampling,
        )
        # ``explanations`` and ``confidence`` line up with these pathways, not with
        # the ranked, capped ``proposals`` below.
        llm_pathways = list(pathways)
        pathways = canonicalize_pathways(pathways)
        if hallucination_check:
            pathways = rank_hallucination(target, pathways)
        # solve_multiple keeps the first k pathways, then skips any with no reactants.
        pathways = [p for p in pathways[:top_k] if p]
        return {
            **record,
            "proposals": pathways,
            "status": 200 if pathways else 504,
            "attempts": attempts,
            "llm_pathways": llm_pathways,
            "explanations": explanations,
            "confidence": confidence,
            **sum_usage(attempts),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

    attempts = []
    pathways, explanations, confidence = llm_pipeline(
        smiles,
        model=model,
        messages=messages,
        enable_thinking=thinking,
        thinking_effort=thinking_effort,
        max_output_tokens=max_output_tokens,
        stability_check=stability_check,
        hallucination_check=hallucination_check,
        trace=attempts,
        sampling=sampling,
    )
    return {
        **record,
        "proposals": pathways,
        "status": 200 if pathways else 504,
        "attempts": attempts,
        "explanations": explanations,
        "confidence": confidence,
        **sum_usage(attempts),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


def sum_usage(attempts: list[dict[str, Any]]) -> dict[str, Any]:
    """Token counts for a molecule: the sum over its ``llm_pipeline`` attempts.

    ``reasoning_tokens`` is ``None`` unless some attempt reported it, so a
    server that never reports reasoning is not shown as reasoning 0 tokens.

    Examples
    --------
    >>> s = sum_usage([{"input_tokens": 10, "output_tokens": 5, "reasoning_tokens": None},
    ...                {"input_tokens": 10, "output_tokens": 7, "reasoning_tokens": 3}])
    >>> s["input_tokens"], s["output_tokens"], s["total_tokens"], s["reasoning_tokens"]
    (20, 12, 32, 3)
    >>> sum_usage([{"status": 200}])["reasoning_tokens"] is None
    True
    """
    totals: dict[str, Any] = {
        key: sum(a.get(key) or 0 for a in attempts)
        for key in (
            "input_tokens", "output_tokens", "reasoning_chars",
            "cache_read_tokens", "cache_write_tokens",
        )
    }
    reported = [a["reasoning_tokens"] for a in attempts if a.get("reasoning_tokens") is not None]
    totals["reasoning_tokens"] = sum(reported) if reported else None
    return usage_fields(totals)


def raw_messages(row: Any, *, model: str, prompt: str = "deepretro") -> list[dict[str, Any]]:
    """The ``raw``-mode prompt for one molecule, as DeepRetro builds it for ``model``.

    Used for Claude and GPT, whose ``raw`` runs go through the closed backends
    (and the Batch API) instead of DeepRetro's own litellm call.
    """
    from chemberta4.deepretro.llm import build_messages

    smiles = row["input"]
    return build_messages(smiles, model, messages=prompt_messages(prompt, smiles))


def raw_record(
    row: Any,
    mol_no: int,
    messages: list[dict[str, Any]],
    response: Any,
    *,
    model: str,
    prompt: str = "deepretro",
    thinking: bool = False,
    thinking_effort: str | None = None,
    stability_check: bool = False,
    hallucination_check: bool = False,
) -> dict[str, Any]:
    """The ``raw``-mode record for one closed-model response.

    Same fields as :func:`generate_one` in ``raw`` mode, plus token usage and cost.
    ``stability_check`` and ``hallucination_check`` are recorded as configured;
    ``raw`` mode applies neither.
    """
    return {
        "mol_no": mol_no,
        "model_id": model,
        "thinking": thinking,
        "thinking_effort": thinking_effort if thinking else None,
        "mode": "raw",
        "prompt": prompt,
        "stability_check": stability_check,
        "hallucination_check": hallucination_check,
        "input": row["input"],
        "ground_truth": row["output"],
        "messages": messages,
        "call_status": 200 if response.ok else response.status,
        "raw": response.text,
        "reasoning": response.reasoning,
        "stop_reason": response.stop_reason or None,
        **usage_fields(response.usage),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


def keep_record(record: dict[str, Any]) -> bool:
    """Whether to checkpoint a record.

    A failed API call is left out so the next run retries that molecule. A
    model that answered but produced nothing parseable *is* kept: that is a
    result about the model, not a transport failure, and it counts as incorrect.

    Examples
    --------
    >>> keep_record({"call_status": 200, "raw": "..."})
    True
    >>> keep_record({"call_status": 504})
    False
    >>> keep_record({"proposals": [], "status": 504})
    True
    """
    return record.get("call_status", 200) == 200


def run_name(
    data_slug: str,
    model: str,
    *,
    mode: str = "raw",
    prompt: str = "deepretro",
    thinking: bool = False,
    thinking_effort: str | None = None,
    az_model: str | None = None,
    stability_check: bool = True,
    hallucination_check: bool = True,
    top_k: int = 3,
) -> str:
    """Directory name for a run, so differing settings never share a checkpoint.

    The last three arguments matter in ``autosolve`` mode only, where their
    defaults are DeepRetro's; a setting that differs from DeepRetro's is named.

    Examples
    --------
    >>> run_name("uspto_50k_test_250", "hosted_vllm/Qwen/Qwen3-8B")
    'uspto_50k_test_250_Qwen3-8B_raw'
    >>> run_name("d", "m/Model", mode="pipeline", thinking=True, thinking_effort="xhigh",
    ...          prompt="ether0")
    'd_Model_think_xhigh_pipeline_ether0prompt'
    >>> run_name("d", "m/Model", mode="autosolve", az_model="Pistachio_100+")
    'd_Model_autosolve_Pistachio_100+'
    >>> run_name("d", "m/Model", mode="autosolve", az_model="USPTO",
    ...          stability_check=False, hallucination_check=False, top_k=5)
    'd_Model_autosolve_USPTO_nostab_nohall_k5'
    """
    model_slug = model.rstrip("/").split("/")[-1]
    think = f"_think_{thinking_effort}" if thinking else ""
    name = f"{data_slug}_{model_slug}{think}_{mode}"
    if mode == "autosolve":
        if az_model:
            name += f"_{az_model}"
        if not stability_check:
            name += "_nostab"
        if not hallucination_check:
            name += "_nohall"
        if top_k != 3:
            name += f"_k{top_k}"
    if prompt != "deepretro":
        name += f"_{prompt}prompt"
    return name
