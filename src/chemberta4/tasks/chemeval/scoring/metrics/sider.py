"""
Original file: https://github.com/USTC-StarTeam/ChemEval/blob/main/Textual/code%20evaluate/sider.py
(multimodal version is identical apart from the Excel output)

Accuracy = correctly predicted (molecule, label) cells / (n molecules * 20 labels), i.e. a
micro average over all 20 side-effect categories.
"""
import ast

labels = [
    "Hepatobiliary disorders", "Metabolism and nutrition disorders", "Eye disorders",
    "Musculoskeletal and connective tissue disorders", "Gastrointestinal disorders",
    "Immune system disorders", "Reproductive system and breast disorders",
    "Neoplasms benign, malignant and unspecified (incl cysts and polyps)", "Endocrine disorders",
    "Vascular disorders", "Blood and lymphatic system disorders", "Skin and subcutaneous tissue disorders",
    "Congenital, familial and genetic disorders", "Respiratory, thoracic and mediastinal disorders",
    "Psychiatric disorders", "Renal and urinary disorders", "Pregnancy, puerperium and perinatal conditions",
    "Ear and labyrinth disorders", "Cardiac disorders", "Nervous system disorders",
]


def _pred_values(pre):
    if not pre or not isinstance(pre, dict):
        return []
    if list(pre.keys()) == labels:
        return list(pre.values())
    return [pre[label] if label in pre else "None" for label in labels]


def sider(golds, preds):
    # the HF dataset stores the gold dict as a python-repr string
    golds1 = [list((ast.literal_eval(g) if isinstance(g, str) else g).values()) for g in golds]
    preds1 = [_pred_values(p) for p in preds]

    total = len(golds1) * len(golds1[0]) if golds1 else 0
    correct = 0
    per_item = []
    for gold_vals, pred_vals in zip(golds1, preds1):
        single = sum(1 for j in range(len(golds1[0]))
                     if len(pred_vals) > j and pred_vals[j] == gold_vals[j])
        correct += single
        per_item.append({"Accuracy": single / len(gold_vals)})

    metrics = {"Accuracy": correct / total if total else 0.0}
    return metrics, per_item
