"""Where the IFEval and IFBench prompts and the IFBench scorer live.

The scorer is the IFBench repository itself, used unchanged: its
``run_eval.py`` and ``evaluation_lib.py`` sit at the repo root and are not part
of the ``ifbench`` wheel, so a checkout is needed. Its registry holds both the
58 IFBench checkers and the 25 original Google IFEval ones
(``ifbench/classic_instructions.py``, verbatim from google-research), so the
same checkout scores both benchmarks.

- IFBench prompts: ``data/IFBench_test.jsonl`` in the checkout.
- IFEval prompts: ``ifeval_input_data.jsonl`` from the ``google/IFEval`` dataset
  on the Hugging Face Hub, downloaded once into ``RAW_DIR``.

The checkout is cloned at :data:`IFBENCH_COMMIT` into ``RAW_DIR/IFBench``, or
``$IFBENCH_DIR`` points at an existing one.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[4]
RAW_DIR = Path(
    os.getenv("CHEMBERTA4_IF_RAW") or REPO_ROOT / "data" / "raw" / "instruction_following"
)

IFBENCH_URL = "https://github.com/allenai/IFBench"
#: The IFBench commit the scores are produced with. Changing it can change scores.
IFBENCH_COMMIT = "36e538d6c7fd293a810c662db36f2e359f87855d"

IFEVAL_URL = (
    "https://huggingface.co/datasets/google/IFEval/resolve/main/ifeval_input_data.jsonl"
)

BENCHMARKS = ("ifeval", "ifbench")


def ifbench_dir() -> Path:
    """The IFBench checkout: ``$IFBENCH_DIR``, else ``RAW_DIR/IFBench``."""
    return Path(os.getenv("IFBENCH_DIR") or RAW_DIR / "IFBench").expanduser()


def _git(*args: str, cwd: Path | None = None) -> str:
    return subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True
    ).stdout.strip()


def ensure_ifbench() -> Path:
    """The IFBench checkout, cloned at :data:`IFBENCH_COMMIT` if it is missing.

    A checkout named by ``$IFBENCH_DIR`` is never cloned into or moved; when it
    is at another commit, a warning says so, since scores may then differ.
    """
    path = ifbench_dir()
    if not (path / "run_eval.py").exists():
        if os.getenv("IFBENCH_DIR"):
            raise SystemExit(f"$IFBENCH_DIR={path} has no run_eval.py; is it an IFBench checkout?")
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"cloning {IFBENCH_URL} at {IFBENCH_COMMIT[:7]} into {path}")
        _git("clone", "--quiet", IFBENCH_URL, str(path))
        _git("checkout", "--quiet", IFBENCH_COMMIT, cwd=path)
    try:
        head = _git("rev-parse", "HEAD", cwd=path)
    except (OSError, subprocess.CalledProcessError):
        head = None
    if head and head != IFBENCH_COMMIT:
        print(f"[!] IFBench checkout {path} is at {head[:7]}, not the pinned {IFBENCH_COMMIT[:7]}")
    return path


def fetch_ifeval() -> Path:
    """``ifeval_input_data.jsonl``, downloaded once into ``RAW_DIR``.

    The write is atomic, so an interrupted download never leaves a truncated
    file that later runs would trust.
    """
    path = RAW_DIR / "ifeval_input_data.jsonl"
    if path.exists() and path.stat().st_size > 0:
        return path
    import requests

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    print(f"downloading {IFEVAL_URL}")
    with requests.get(IFEVAL_URL, timeout=120) as r:
        r.raise_for_status()
        tmp.write_bytes(r.content)
    os.replace(tmp, path)
    return path


def prompts_path(benchmark: str) -> Path:
    """The prompt file of ``benchmark``, fetched if it is not there yet."""
    if benchmark == "ifeval":
        return fetch_ifeval()
    if benchmark == "ifbench":
        return ensure_ifbench() / "data" / "IFBench_test.jsonl"
    raise ValueError(f"unknown benchmark {benchmark!r}; choose from {BENCHMARKS}")


def load(benchmark: str) -> list[dict[str, Any]]:
    """The benchmark's rows: ``key``, ``prompt``, ``instruction_id_list``, ``kwargs``."""
    with open(prompts_path(benchmark), encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def prepare(benchmarks: list[str] | None = None) -> None:
    """Fetch the prompts and the scorer, and let the scorer download its NLTK data.

    ``ifbench.instructions_util`` downloads the NLTK data it needs on first
    import. Importing it here, from the checkout, does that before any run.
    """
    for name in benchmarks or BENCHMARKS:
        print(f"{name}: {len(load(name))} prompts in {prompts_path(name)}")
    checkout = ensure_ifbench()
    subprocess.run([sys.executable, "-c", "import evaluation_lib"], cwd=checkout, check=True)
    print(f"scorer ready: {checkout}")
