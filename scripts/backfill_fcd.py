#!/usr/bin/env python
"""Recompute the blank mol_design FCD of published ChemLLMBench runs.

FCD came out blank (NaN) in every run because fcd 1.2.2 calls
``scipy.linalg.sqrtm(..., disp=False)``, which scipy 1.18 removed.
``molecule_design._compute_fcd`` no longer depends on that call.
This script re-scores each run's mol_design groups from the ``results.jsonl``
already on the Hub and fills in only the ``fcd`` value in ``metrics.csv`` and
``summary.json``. A group is patched only if its record count and its
exact / validity / valid_predictions match the published numbers, so the same
records are known to have been scored.

    python scripts/backfill_fcd.py            # dry run: print table, write ./fcd_backfill/
    python scripts/backfill_fcd.py --push     # upload the patched files (needs $HF_TOKEN)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

# scripts/evaluate.py would otherwise shadow the HF `evaluate` package that
# the mol_design BLEU metric imports.
sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != Path(__file__).resolve().parent]

import pandas as pd
from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")  # model answers include many unparsable SMILES

from chemberta4.evaluation.hub import hub_token
from chemberta4.evaluation.runner import load_jsonl
from chemberta4.tasks.chemllmbench.registry import TASKS
from chemberta4.tasks.chemllmbench.run import _plain, _raw_output

TASK = "mol_design"
CHECKED = ("exact", "validity", "valid_predictions")


def find_runs(api: HfApi, repo: str) -> list[str]:
    """Run ids under chemllmbench/ that have a metrics.csv."""
    files = api.list_repo_files(repo, repo_type="dataset")
    return sorted(
        f.split("/")[1] for f in files
        if f.startswith("chemllmbench/") and f.endswith("/metrics.csv") and f.count("/") == 2
    )


def score_groups(results_path: Path) -> dict[tuple[int, str], tuple[int, dict]]:
    """{(k, strategy): (n, metrics)} for mol_design, scored as evaluate_run does."""
    task = TASKS[TASK]
    family = task.family()
    groups: dict[tuple[int, str], list[dict]] = defaultdict(list)
    for rec in load_jsonl(results_path):
        if rec.get("task") != TASK or rec.get("status") == "api_error":
            continue
        groups[(int(rec["k"]), rec["strategy"])].append(rec)

    out = {}
    for key, recs in sorted(groups.items()):
        recs = sorted({int(r["row"]): r for r in recs}.values(), key=lambda r: int(r["row"]))
        preds = [_plain(family.parse(_raw_output(r), task.subtask)) for r in recs]
        refs = [r["ground_truth"] for r in recs]
        if hasattr(family, "score_references"):
            refs = family.score_references(task.subtask, [r["row"] for r in recs], refs)
        metrics = {m: _plain(v) for m, v in family.score(refs, preds, task.subtask).items()}
        out[key] = (len(recs), metrics)
    return out


def backfill_run(repo: str, run: str, out_dir: Path, token: str | None) -> list[Path] | None:
    """Patch one run's files into out_dir/run. Returns the paths written, or None."""
    def get(name: str) -> Path:
        return Path(hf_hub_download(repo, f"chemllmbench/{run}/{name}", repo_type="dataset", token=token))

    metrics = pd.read_csv(get("metrics.csv"))
    blank = (metrics["task"] == TASK) & (metrics["metric"] == "fcd") & metrics["value"].isna()
    if not blank.any():
        print(f"{run}: no blank fcd, skipping")
        return None

    summary = json.loads(get("summary.json").read_text())
    scored = score_groups(get("results.jsonl"))
    patched = 0
    for idx in metrics.index[blank]:
        k, strategy, n = int(metrics.at[idx, "k"]), metrics.at[idx, "strategy"], int(metrics.at[idx, "n"])
        if (k, strategy) not in scored:
            print(f"{run} k={k} {strategy}: no records in results.jsonl, SKIPPED")
            continue
        n_new, new = scored[(k, strategy)]
        published = metrics[(metrics["task"] == TASK) & (metrics["k"] == k) & (metrics["strategy"] == strategy)]
        published = dict(zip(published["metric"], published["value"]))
        bad = [m for m in CHECKED if not math.isclose(float(published[m]), float(new[m]), abs_tol=1e-9)]
        if n_new != n or bad:
            print(f"{run} k={k} {strategy}: MISMATCH (n {n} vs {n_new}; "
                  + ", ".join(f"{m} {published[m]} vs {new[m]}" for m in bad) + "), SKIPPED")
            continue
        fcd = new["fcd"]
        if fcd is None or math.isnan(fcd):
            print(f"{run} k={k} {strategy}: FCD still could not be computed, SKIPPED")
            continue
        print(f"{run:<28} k={k:<3} {strategy:<8} n={n:<4} fcd: blank -> {fcd:.4f}")
        metrics.at[idx, "value"] = fcd
        summary[TASK][f"k{k}_{strategy}"]["fcd"] = fcd
        patched += 1

    if not patched:
        return None
    dest = out_dir / run
    dest.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(dest / "metrics.csv", index=False)
    (dest / "summary.json").write_text(json.dumps(summary, indent=2))
    return [dest / "metrics.csv", dest / "summary.json"]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", default="harindhar10/chemberta4-evals")
    p.add_argument("--runs", nargs="*", help="run ids under chemllmbench/ (default: all)")
    p.add_argument("--out", type=Path, default=Path("fcd_backfill"))
    p.add_argument("--push", action="store_true", help="upload the patched files to the Hub")
    args = p.parse_args()

    token = hub_token()
    api = HfApi(token=token)
    runs = args.runs or find_runs(api, args.repo)
    ops = []
    for run in runs:
        for path in backfill_run(args.repo, run, args.out, token) or []:
            ops.append(CommitOperationAdd(f"chemllmbench/{run}/{path.name}", str(path)))

    if not ops:
        print("nothing to upload")
        return
    if not args.push:
        print(f"\ndry run: patched files are in {args.out}/; rerun with --push to upload")
        return
    if not token:
        raise SystemExit("set HF_TOKEN to push")
    api.create_commit(
        args.repo, operations=ops, repo_type="dataset",
        commit_message="chemllmbench: backfill mol_design FCD (scipy 1.18 sqrtm fix)",
    )
    print(f"\npushed {len(ops)} files to https://huggingface.co/datasets/{args.repo}")


if __name__ == "__main__":
    main()
