"""
Original files:
  https://github.com/USTC-StarTeam/ChemEval/blob/main/Textual/code%20evaluate/regression_new.py
  https://github.com/USTC-StarTeam/ChemEval/blob/main/Multimodel/3_code_evaluate/regression.py

Per file:
  * prediction / gold -> last number in the string (extract_number)
  * predictions outside [-1000, 1000] or without a number are "no answer" (excluded)
  * RMSE, RAE, R2, NRMSE are computed on the valid rows only
  * Valid Output Ratio = valid rows / all rows   (the "(xx%)" next to NRMSE in the paper)
  * NRMSE: text       = RMSE / (max(gold) - min(gold))   over the valid rows
           multimodal = RMSE / mean(|gold|)              over ALL rows of the file
"""
import re

import numpy as np


def extract_number(input_string):
    match = re.search(r"[-+]?\d*\.?\d+(?=\D*$)", input_string)
    return float(match.group()) if match else None


def _safe_float(value):
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def regression(golds, preds, name="", multimodal=False):
    gold_nums, pred_nums = [], []
    for gold, pre in zip(golds, preds):
        if (not multimodal and "时间" in name and ("min" in str(pre) or "m" in str(pre))
                and "h" not in str(pre)):
            pre_num = extract_number(str(pre))
            pre_num = pre_num / 60 if pre_num is not None else None
        else:
            # (the official "温度" Kelvin branch is overwritten on the next line, i.e. a no-op)
            pre_num = extract_number(str(pre))
        gold_num = extract_number(str(gold))

        num = _safe_float(pre_num)
        if num is None or num > 1000 or num < -1000:
            num = None
        pred_nums.append(num)
        gold_nums.append(gold_num)

    n = len(pred_nums)
    pairs = [(g, p) for g, p in zip(gold_nums, pred_nums) if p is not None and g is not None]
    valid = len(pairs)
    metrics = {"NRMSE": None, "RMSE": None, "RAE": None, "R2": None,
               "Valid Output Ratio": valid / n if n else 0.0}
    per_item = [{"pred": p, "gold": g, "valid": int(p is not None and g is not None)}
                for g, p in zip(gold_nums, pred_nums)]
    if valid == 0:
        return metrics, per_item

    g = np.array([x[0] for x in pairs], dtype=float)
    p = np.array([x[1] for x in pairs], dtype=float)
    rmse = float(np.sqrt(np.mean((g - p) ** 2)))
    metrics["RMSE"] = rmse

    baseline = np.sum(np.abs(g - g.mean()))
    metrics["RAE"] = float(np.sum(np.abs(g - p)) / baseline) if baseline > 0 else None
    tss = np.sum((g - g.mean()) ** 2)
    metrics["R2"] = float(1 - np.sum((g - p) ** 2) / tss) if tss > 0 else None

    if multimodal:
        all_gold = np.array([x for x in gold_nums if x is not None], dtype=float)
        denom = float(np.mean(np.abs(all_gold))) if len(all_gold) else 0.0
    else:
        denom = float(g.max() - g.min())
    # official code divides anyway (-> inf); we report None when the denominator is 0
    metrics["NRMSE"] = rmse / denom if denom > 0 else None
    return metrics, per_item
