"""
Original file: https://github.com/USTC-StarTeam/ChemEval/blob/main/Textual/code%20evaluate/relation_extraction.py

Chemical Entity Relationship Classification: set-F1 over "(chemical,disease)" pairs
(spaces removed, lower-cased). An answer without "(" is re-paired two items at a time.
File score = mean row F1.
"""
import re


def calculate_f1_score(true_entities, predicted_entities):
    pattern = r"\(.*?\)"
    true_entities = set(re.findall(pattern, true_entities.replace(" ", "")))
    predicted_entities = set(re.findall(pattern, predicted_entities.replace(" ", "")))
    tp = len(true_entities & predicted_entities)
    precision = tp / len(predicted_entities) if predicted_entities else 0
    recall = tp / len(true_entities) if true_entities else 0
    return 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0


def relation_extract(golds, preds):
    per_item = []
    for gold, pre in zip(golds, preds):
        if isinstance(pre, str) and "(" not in pre and len(pre) != 0:
            pre_list = pre.replace(";", ",").split(",")
            pairs = [f"({pre_list[k]}, {pre_list[k + 1]})"
                     for k in range(0, len(pre_list), 2) if k + 1 < len(pre_list)]
            pre = ",".join(pairs)
        if pre is None:
            f1 = 0
        else:
            # the official code re-uses the PREVIOUS row's F1 for list answers (stale variable);
            # we score str(list) instead
            f1 = calculate_f1_score(str(gold).lower(), str(pre).lower())
        per_item.append({"F1": f1})
    f1 = sum(x["F1"] for x in per_item) / len(per_item) if per_item else 0.0
    return {"F1": f1}, per_item
