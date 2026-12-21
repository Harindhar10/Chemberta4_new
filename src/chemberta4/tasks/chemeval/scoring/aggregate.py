"""Writes the result files shared by Textual/evaluate.py and Multimodal/evaluate.py.

  <stem>_per_file_scores.json   one entry per task file (and shot)
  <stem>_aggregated_scores.json level -> dimension -> task code [-> shot]
  <stem>_items.jsonl            every row: extracted answer, judge reply, per-row scores

Aggregation: a task code made of several files (e.g. MolPC = BBBP + ClinTox + HIV + SIDER +
polarity) gets the UNWEIGHTED MEAN of its files' metrics (each metric averaged over the files
that report it). `primary_score` is the primary metric on the paper's scale (x100 for
Accuracy / F1 / LLM Score / Tanimoto / Overlap / Exact Match / BLEU; L2 and NRMSE raw).
"""
import json
import math
import os
from collections import defaultdict

from chemberta4.tasks.chemeval.scoring.names_text import PERCENT_METRICS, TASK_LEVEL


def paper_scale(metric, value):
    if value is None:
        return None
    return round(value * 100, 2) if metric in PERCENT_METRICS else round(value, 4)


def _clean(v):
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return None
    if hasattr(v, "item"):          # numpy scalar
        return v.item()
    return v


def file_record(filename, task_code, task_name, primary, n, metrics, notes, shot=None):
    rec = {"filename": filename}
    if shot is not None:
        rec["shot"] = shot
    rec.update({
        "task_code": task_code,
        "task_name": task_name,
        "num_samples": n,
        "primary_metric": primary,
    })
    if metrics is None:
        rec["metrics"] = {primary: None, "skipped": True}
        rec["primary_score"] = None
    else:
        rec["metrics"] = {k: _clean(v) for k, v in metrics.items()}
        rec["primary_score"] = paper_scale(primary, rec["metrics"].get(primary))
    if notes:
        rec["notes"] = notes
    return rec


def aggregate(records, split):
    groups = defaultdict(list)
    for r in records:
        groups[(r["task_code"], r.get("shot"))].append(r)

    out = {}
    for (code, shot), recs in sorted(groups.items(), key=lambda kv: (kv[0][0], str(kv[0][1]))):
        level, dim = TASK_LEVEL.get(code, ("Other", "Other"))
        primary = recs[0]["primary_metric"]
        scored = [r for r in recs if not r["metrics"].get("skipped")]
        entry = {
            "files": [r["filename"] for r in recs],
            "num_samples": sum(r["num_samples"] for r in recs),
            "primary_metric": primary,
        }
        if not scored:
            entry["metrics"] = {primary: None, "skipped": True}
        else:
            keys = []
            for r in scored:
                keys += [k for k in r["metrics"] if k not in keys]
            metrics = {}
            for k in keys:
                vals = [r["metrics"][k] for r in scored if isinstance(r["metrics"].get(k), (int, float))]
                metrics[k] = sum(vals) / len(vals) if vals else None
            entry["metrics"] = metrics
            if len(scored) < len(recs):
                entry["note"] = f"{len(recs) - len(scored)} of {len(recs)} files skipped"
        entry["primary_score"] = paper_scale(primary, entry["metrics"].get(primary))

        node = out.setdefault(level, {}).setdefault(dim, {})
        if shot is None:
            node[code] = entry
        else:
            node.setdefault(code, {})[shot] = entry
    return {"benchmark": "ChemEval", "split": split, "results_by_level": out}


def write_reports(records, items, split, input_file, output_dir=None):
    stem = os.path.splitext(os.path.basename(input_file))[0]
    output_dir = output_dir or os.path.dirname(os.path.abspath(input_file))
    os.makedirs(output_dir, exist_ok=True)

    per_file = {}
    for r in records:
        key = r["filename"] + (f" [{r['shot']}]" if r.get("shot") else "")
        per_file[key] = r
    paths = {
        "per_file": os.path.join(output_dir, f"{stem}_per_file_scores.json"),
        "aggregated": os.path.join(output_dir, f"{stem}_aggregated_scores.json"),
        "items": os.path.join(output_dir, f"{stem}_items.jsonl"),
    }
    with open(paths["per_file"], "w", encoding="utf-8") as f:
        json.dump(per_file, f, ensure_ascii=False, indent=2)
    with open(paths["aggregated"], "w", encoding="utf-8") as f:
        json.dump(aggregate(records, split), f, ensure_ascii=False, indent=2)
    with open(paths["items"], "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps({
                "idx": it.idx, "filename": it.filename, "shot": it.shot, "img_name": it.img_name,
                "task_code": it.task_code, "gold": it.gold, "extracted": it.extracted,
                "judge_output": it.judge_output, "scores": it.scores,
            }, ensure_ascii=False, default=str) + "\n")
    return paths
