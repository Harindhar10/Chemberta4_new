"""
Original files:
  https://github.com/USTC-StarTeam/ChemEval/blob/main/Textual/code%20evaluate/classification.py
  https://github.com/USTC-StarTeam/ChemEval/blob/main/Multimodel/3_code_evaluate/classification.py

Note: the official classify() picks the scorer with
    if "化学文献主题分类" or "Chemical_Literature_Topic_Classification" in name:
which is always True, so EVERY classification file is scored with calculate_accuracy2
("gold is a substring of the prediction"). For Yes/No and A-D answers this is identical to
exact match; for topic classification it is the intended scorer. We reproduce that.
"""


def calculate_accuracy2(gold_label_list, pred_label_list):
    assert len(pred_label_list) == len(gold_label_list)
    num_all = len(pred_label_list)
    num_correct = 0
    num_invalid = 0
    correct = []
    for pred_label, gold_label in zip(pred_label_list, gold_label_list):
        if pred_label is None:
            num_invalid += 1
            correct.append(0)
            continue
        hit = str(gold_label) in str(pred_label)
        num_correct += hit
        correct.append(int(hit))
    accuracy = num_correct / num_all if num_all > 0 else 0
    return accuracy, num_all - num_invalid, correct


def classification(golds, preds):
    golds_n, preds_n = [], []
    for gold, pre in zip(golds, preds):
        gold = str(gold).replace("正确", "Yes").replace("错误", "No")
        if isinstance(pre, str):
            pre = pre.replace("<end>", "").replace("正确", "Yes").replace("错误", "No").strip()
        golds_n.append(gold)
        preds_n.append(pre)

    accuracy, valid, correct = calculate_accuracy2(golds_n, preds_n)
    n = len(golds_n)
    metrics = {"Accuracy": accuracy, "Valid Output Ratio": valid / n if n else 0.0}
    per_item = [{"Accuracy": c} for c in correct]
    return metrics, per_item
