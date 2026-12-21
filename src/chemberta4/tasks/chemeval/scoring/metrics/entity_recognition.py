"""
Original file: https://github.com/USTC-StarTeam/ChemEval/blob/main/Textual/code%20evaluate/entity_recognition.py

Token-tagging tasks (Reaction Product Extraction / Substrate Extraction): the answer is a list of
BIO labels. A label is correct when it equals the gold label at the same position.
Accuracy = correct labels / gold labels, summed over the WHOLE file (micro average, not the
mean of per-row accuracies).
"""
import ast


def _answer_labels(answer, n_gold):
    if answer is None:
        return ["X"] * n_gold
    if isinstance(answer, list):
        try:
            return [s.replace(" ", "") for s in answer]
        except AttributeError:
            return ["X"] * n_gold
    if isinstance(answer, str):
        answer = answer.replace("<end>", "").replace("```", "")
        try:
            return ast.literal_eval(answer)
        except Exception:
            # official condition is `'["' not in a or "['" not in a`, true for almost every string
            if '["' not in answer or "['" not in answer:
                try:
                    return ast.literal_eval(answer.replace("[", '["').replace("]", '"]')
                                            .replace(", ", '", "'))
                except Exception:
                    return ["X"] * n_gold
            return ["X"] * n_gold
    return ["X"] * n_gold


def recognize(golds, preds):
    total_correct, total_count = 0, 0
    per_item = []
    for gold, answer in zip(golds, preds):
        gold_labels = ast.literal_eval(gold) if isinstance(gold, str) else gold
        answer_labels = _answer_labels(answer, len(gold_labels))
        try:
            correct = sum(1 for x, y in zip(answer_labels, gold_labels) if x == y)
        except TypeError:          # literal_eval gave a non-iterable (e.g. a number)
            correct = 0
        total_correct += correct
        total_count += len(gold_labels)
        per_item.append({"Accuracy": correct / len(gold_labels) if gold_labels else 0.0})
    accuracy = total_correct / total_count if total_count > 0 else 0.0
    return {"Accuracy": accuracy}, per_item
