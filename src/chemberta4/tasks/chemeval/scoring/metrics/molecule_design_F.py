"""
Original files:
  https://github.com/USTC-StarTeam/ChemEval/blob/main/Textual/code%20evaluate/molecule_design_F.py
  https://github.com/USTC-StarTeam/ChemEval/blob/main/Multimodel/3_code_evaluate/molecule_design_F.py

IUPAC -> molecular formula / SMILES -> molecular formula.
Formulas are turned into element-count vectors; per row
  L2     = 1 / (1 + ||pred - gold||_2)     (the paper's "L2", higher is better, 0..1)
  L1     = 1 / (1 + ||pred - gold||_1)
  Cosine = cosine similarity of the two count vectors
File score = mean over all rows.
Text: a missing / unparsable prediction scores 0 on every metric.
Multimodal: no such guard -- an empty prediction is the zero vector, so L2 = 1/(1+||gold||).
"""
import re
from collections import defaultdict

import numpy as np


def re_formers_DFM(string):
    match = re.search(r'"answer":\s*"([A-Za-z0-9]+)"', string)
    return match.group(1) if match else string


def parse_molecular_formula(formula):
    counts = defaultdict(int)
    for element, count in re.findall(r"([A-Z][a-z]*)(\d*)", formula):
        counts[element] += int(count) if count else 1
    return dict(counts)


def _vectors(pred_vec, gold_vec):
    atoms = sorted(set(pred_vec) | set(gold_vec))
    v1 = np.array([pred_vec.get(a, 0) for a in atoms], dtype=float)
    v2 = np.array([gold_vec.get(a, 0) for a in atoms], dtype=float)
    return v1, v2


def _cosine(v1, v2):
    # sklearn.metrics.pairwise.cosine_similarity returns 0 for a zero vector
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    return float(v1 @ v2 / (n1 * n2)) if n1 > 0 and n2 > 0 else 0.0


def design_F(golds, preds, multimodal=False):
    per_item = []
    for gold, pre in zip(golds, preds):
        if pre is not None and not isinstance(pre, str):
            pre = str(pre)
        gold_vec = parse_molecular_formula(str(gold))

        if multimodal:
            pred_vec = parse_molecular_formula(re_formers_DFM(pre or ""))
        else:
            pred_vec = parse_molecular_formula(re_formers_DFM(pre)) if pre else None

        if not multimodal and not pred_vec:
            per_item.append({"L2": 0, "L1": 0, "Cosine": 0})
            continue
        v1, v2 = _vectors(pred_vec, gold_vec)
        per_item.append({
            "L2": 1 / (1 + float(np.linalg.norm(v1 - v2))),
            "L1": 1 / (1 + float(np.sum(np.abs(v1 - v2)))),
            "Cosine": _cosine(v1, v2),
        })

    n = len(per_item)
    metrics = {k: (sum(x[k] for x in per_item) / n if n else 0.0) for k in ("L2", "L1", "Cosine")}
    return metrics, per_item
