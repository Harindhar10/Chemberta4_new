#!/usr/bin/env python
"""Evaluate a vLLM-served model on MoleculeNet, retrosynthesis, ChemLLMBench or ChemEval.

Start the server first, in its own environment::

    vllm serve Qwen/Qwen3-8B --dtype bfloat16 --max-model-len 17408 \
        --enable-prefix-caching [--reasoning-parser qwen3]

then point this at it::

    export HOSTED_VLLM_API_BASE=http://localhost:8000/v1

    python scripts/evaluate.py --task moleculenet \
        --model hosted_vllm/Qwen/Qwen3-8B --shots 0,5 --seeds 0 --limit 50

    python scripts/evaluate.py --task retrosynthesis \
        --model hosted_vllm/Qwen/Qwen3-8B --mode raw --limit 10

    python scripts/evaluate.py --task chemllmbench \
        --model hosted_vllm/Qwen/Qwen3-8B --subtasks property_prediction --shots 0,10

ChemEval has two entry points over one run directory, in either modality::

    python scripts/evaluate.py --task chemeval --modality text \
        --model hosted_vllm/Qwen/Qwen3-8B --stage generate

    python scripts/evaluate.py --task chemeval --modality text \
        --model hosted_vllm/Qwen/Qwen3-8B --stage evaluate

The judge defaults to the official gpt-4o-2024-08-06 (needs OPENAI_API_KEY);
``--judge-model none`` turns it off. ChemEval can also evaluate a hosted,
closed-source model through litellm, with no server to start::

    export OPENAI_API_KEY=...   # or ANTHROPIC_API_KEY for claude-* models
    python scripts/evaluate.py --task chemeval --modality text \
        --model gpt-4o-2024-08-06

Every task is resumable: finished items are read back from the run's JSONL
checkpoint and skipped, so an interrupted run is restarted with the same
command. Items that failed at the API are not checkpointed and are retried.

``--config`` reads defaults from a YAML file; anything given on the command
line wins. ``--perf`` records what the server was doing during generation.
``--hf-repo`` publishes the run to a public dataset repo on the Hugging Face Hub.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
# Python puts this script's directory first on sys.path, where this file would
# shadow the Hugging Face `evaluate` package that ChemLLMBench's caption and
# design metrics import. Nothing here imports a sibling script, so drop it.
sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != Path(__file__).resolve().parent]
sys.path.insert(0, str(REPO_ROOT / "src"))

#: ChemEval's official judge; mirrored from chemberta4.tasks.chemeval.judge so
#: --help does not have to import the package.
DEFAULT_JUDGE_MODEL = "gpt-4o-2024-08-06"


def load_config(path: str | None) -> dict:
    """Read a YAML config, or return an empty dict when none was given."""
    if not path:
        return {}
    import yaml

    with open(path) as f:
        return yaml.safe_load(f) or {}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument(
        "--task",
        required=True,
        choices=["moleculenet", "retrosynthesis", "chemllmbench", "chemeval"],
    )
    p.add_argument("--model", help="litellm id, e.g. hosted_vllm/Qwen/Qwen3-8B")
    p.add_argument("--config", help="YAML defaults; command-line flags win")
    p.add_argument("--out-root", default=None, help="default: outputs/ in the repo")

    gen = p.add_argument_group("generation")
    gen.add_argument("--thinking", action=argparse.BooleanOptionalAction, default=None)
    gen.add_argument(
        "--thinking-effort",
        choices=["low", "medium", "high", "max"],
        default=None,
        help="reasoning_effort sent with --thinking; high and max both map to "
        "Qwen3.8's xhigh, its most verbose level",
    )
    gen.add_argument(
        "--max-output-tokens",
        type=int,
        default=None,
        help="default: 1024, or 16384 with --thinking",
    )
    gen.add_argument(
        "--workers", type=int, default=None, help="concurrent requests; vLLM batches them"
    )
    gen.add_argument("--limit", type=int, default=None)

    mol = p.add_argument_group("moleculenet")
    mol.add_argument("--datasets", default=None, help="comma-separated; default is all")
    mol.add_argument(
        "--shots",
        default=None,
        help="comma-separated k values; 0 = zero-shot (also used by chemllmbench, default 0)",
    )
    mol.add_argument("--seeds", default=None, help="comma-separated; each seed is a full pass")
    mol.add_argument("--split", default=None)

    retro = p.add_argument_group("retrosynthesis")
    retro.add_argument("--mode", choices=["raw", "pipeline", "autosolve"], default=None)
    retro.add_argument("--prompt", choices=["deepretro", "ether0"], default=None)
    retro.add_argument("--data", default=None, help="dataset name or path to a CSV")
    retro.add_argument(
        "--stability-check",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="default: on in autosolve mode (DeepRetro's default), off otherwise",
    )
    retro.add_argument(
        "--hallucination-check",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="default: on in autosolve mode (DeepRetro's default), off otherwise",
    )
    retro.add_argument(
        "--az-model",
        default=None,
        help="autosolve mode: AiZynthFinder model folder under $AZ_MODELS_PATH "
        "(default: Pistachio_100+, DeepRetro's default)",
    )
    retro.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="autosolve mode: LLM pathways kept per molecule (default: 3, as DeepRetro's batch runner)",
    )
    retro.add_argument(
        "--az-workers",
        type=int,
        default=None,
        help="autosolve mode: parallel AZ processes, each loads its own model (default: 4)",
    )
    retro.add_argument(
        "--az-cache",
        default=None,
        help="autosolve mode: AZ checkpoint shared across LLM runs "
        "(default: <out-root>/az_cache/<data>_<az-model>.jsonl)",
    )

    bench = p.add_argument_group("chemllmbench")
    bench.add_argument(
        "--subtasks",
        default=None,
        help="comma-separated task keys or groups, e.g. bbbp,name_prediction (default: all)",
    )
    bench.add_argument(
        "--strategy",
        choices=["random", "scaffold"],
        default=None,
        help="few-shot example selection (default: random); selection tasks are zero-shot only",
    )

    chemeval = p.add_argument_group("chemeval")
    chemeval.add_argument(
        "--modality",
        choices=["text", "multimodal"],
        default=None,
        help="which ChemEval split to run (default: text); multimodal sends each row's "
        "image with its query and needs a vision model",
    )
    chemeval.add_argument(
        "--stage",
        choices=["generate", "evaluate", "all"],
        default=None,
        help="generate writes results.jsonl, evaluate scores it, all does both (default: all)",
    )
    chemeval.add_argument(
        "--judge-model",
        default=None,
        help="litellm id of the LLM judge: a hosted model (needs its API key, e.g. "
        "$OPENAI_API_KEY) or a hosted_vllm/... id. ChemEval's LLM-rated tasks cannot be "
        "scored without one, and multimodal answers are extracted with it. "
        "'none' turns it off (default: gpt-4o-2024-08-06, the official judge)",
    )
    chemeval.add_argument(
        "--judge-workers",
        type=int,
        default=None,
        help="concurrent judge calls (default: 16, to stay under hosted rate limits)",
    )

    obs = p.add_argument_group("observability")
    obs.add_argument(
        "--perf",
        action="store_true",
        default=None,
        help="record server throughput and latency from /metrics into perf.json",
    )
    obs.add_argument("--wandb-project", default=None, help="log the run to this W&B project")
    obs.add_argument("--wandb-api-key", default=None, help="default: $WANDB_API_KEY")
    obs.add_argument("--tag", default=None, help="free-form label for the serving setup")
    obs.add_argument(
        "--hf-repo",
        default=None,
        help="push generations, metrics and hyperparameters to this public "
        "HF dataset repo, e.g. you/chemberta4-evals",
    )
    obs.add_argument("--hf-token", default=None, help="write token; default: $HF_TOKEN")
    return p


def resolve(args: argparse.Namespace, config: dict) -> argparse.Namespace:
    """Fill unset flags from the config file, then from the built-in defaults."""
    defaults = {
        "thinking": False,
        "thinking_effort": "medium",
        "workers": None,
        "split": "test",
        "shots": None,
        "seeds": "0",
        "datasets": None,
        "subtasks": "all",
        "strategy": "random",
        "mode": "raw",
        "prompt": "deepretro",
        "data": None,
        "az_model": "Pistachio_100+",
        "az_workers": 4,
        "top_k": 3,
        "az_cache": None,
        "perf": False,
        "limit": None,
        "max_output_tokens": None,
        "wandb_project": None,
        "hf_repo": None,
        "tag": None,
        "modality": "text",
        "stage": "all",
        "judge_model": DEFAULT_JUDGE_MODEL,
        "judge_workers": 16,
    }
    for key, fallback in defaults.items():
        if getattr(args, key, None) is None:
            setattr(args, key, config.get(key, fallback))
    # DeepRetro's AutoSolver runs the stability and hallucination checks by default;
    # the other modes keep them opt-in. The mode is known by now, so the fallback
    # can depend on it. A value set on the command line or in the config still wins.
    for key in ("stability_check", "hallucination_check"):
        if getattr(args, key, None) is None:
            setattr(args, key, config.get(key, args.mode == "autosolve"))
    if args.model is None:
        args.model = config.get("model")
    if not args.model:
        sys.exit("--model is required (or set `model:` in --config)")
    if args.workers is None:
        # vLLM batches whatever arrives, so many requests in flight is the point;
        # a hosted API rate-limits instead, so ChemEval starts it lower. Rate-limit
        # errors are retried with backoff either way.
        hosted = args.task == "chemeval" and not str(args.model).lower().startswith("hosted_vllm/")
        args.workers = 16 if hosted else 64
    if args.workers < 1 or args.judge_workers < 1:
        sys.exit("--workers and --judge-workers must be at least 1")
    if args.max_output_tokens is None:
        args.max_output_tokens = 16384 if args.thinking else 1024
    if args.out_root is None:
        args.out_root = config.get("out_root") or str(REPO_ROOT / "outputs")
    return args


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args = resolve(args, load_config(args.config))

    if args.task == "moleculenet":
        from chemberta4.cli import run_moleculenet

        run_moleculenet(args)
    elif args.task == "chemllmbench":
        from chemberta4.cli import run_chemllmbench

        run_chemllmbench(args)
    elif args.task == "chemeval":
        from chemberta4.cli import run_chemeval

        run_chemeval(args)
    else:
        from chemberta4.cli import run_retrosynthesis

        run_retrosynthesis(args)


if __name__ == "__main__":
    main()
