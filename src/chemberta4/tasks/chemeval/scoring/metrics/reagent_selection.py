"""
Original file: https://github.com/USTC-StarTeam/ChemEval/blob/main/Textual/code%20evaluate/reagent_selection.py
(multimodal version is the same)

Per row: set-F1 between RDKit-canonical gold molecules and predicted molecules (split on "."
and on the word "and"). File score = mean row F1.

Faithfully kept quirks of the official script (they shape the published numbers):
  * the gold is first run through selfies.decoder(); for SMILES with bracket atoms ([C@H], [Na+],
    ...) this returns a non-empty string, the gold is REPLACED by it and the predictions are
    then SELFIES-decoded as well (flag == 1).
  * if a gold cannot be parsed by RDKit the official loop `break`s: that row and every row after
    it are not scored. (Never happens on the text split; happens on the first row of the
    multimodal PathA file, whose gold is a reaction SMILES -> no rows scored -> paper reports 0.)
"""
import ast

import selfies as sf
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")


def calculate_f1_score(true_entities, predicted_entities):
    true_entities = set(true_entities)
    predicted_entities = set(predicted_entities)
    tp = len(true_entities & predicted_entities)
    precision = tp / len(predicted_entities) if predicted_entities else 0
    recall = tp / len(true_entities) if true_entities else 0
    return 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0


def _gold_molecules(gold_raw):
    """Returns (canonical gold list, flag) or (None, 0) when RDKit cannot parse the gold."""
    flag = 0
    try:
        gold_data = ast.literal_eval(gold_raw)
    except (SyntaxError, ValueError, TypeError):
        gold_data = gold_raw
    if isinstance(gold_data, list):
        gold = ".".join(gold_data).replace(" ", "").replace("and", ".").replace("\n", "")
    else:
        gold = str(gold_data).replace(" ", "").replace("and", ".").replace("\n", "")
    try:
        gold1 = sf.decoder(gold)
        if gold1 != "":
            gold, flag = gold1, 1
    except Exception:
        pass
    mol = Chem.MolFromSmiles(gold)
    if mol is None:
        return None, 0
    return list(set(Chem.MolToSmiles(mol).split("."))), flag


def _pred_string(pre_data):
    if isinstance(pre_data, list):
        try:
            return ".".join(pre_data).replace(" ", "").replace("and", ".")
        except TypeError:
            flat = [p for sub in pre_data for p in (sub if isinstance(sub, (list, tuple)) else [sub])]
            return ".".join(str(p) for p in flat).replace(" ", "").replace("and", ".")
    if isinstance(pre_data, str):
        return pre_data.replace(" ", "").replace("and", ".")
    return pre_data


def select(golds, preds):
    per_item = []
    notes = []
    stopped = False
    for i, (gold_raw, pre_data) in enumerate(zip(golds, preds)):
        if stopped:
            per_item.append({"F1": None})
            continue
        gold_list, flag = _gold_molecules(gold_raw)
        if gold_list is None:
            stopped = True
            notes.append(f"gold of row {i} is not a parseable SMILES; the official script stops "
                         f"scoring the file here ({len(golds) - i} rows not scored)")
            per_item.append({"F1": None})
            continue

        pre = _pred_string(pre_data)
        if isinstance(pre, str) and pre.endswith("n"):
            pre = pre[:-1]
        if isinstance(pre, str) and pre.endswith("\n"):
            pre = pre[:-1]
        if (isinstance(pre, str) and pre.count("[") == 1 and pre.count("]") == 1
                and pre.startswith("[") and pre.endswith("]")):
            pre = pre[1:-1]

        pre_list = []
        if pre is not None:
            for mol in str(pre).split("."):
                try:
                    if flag == 1:
                        mol = sf.decoder(mol)
                    m = Chem.MolFromSmiles(mol)
                    if m is None:
                        continue
                    pre_list.append(Chem.MolToSmiles(m))
                except Exception:
                    continue
        per_item.append({"F1": calculate_f1_score(gold_list, pre_list)})

    scored = [x["F1"] for x in per_item if x["F1"] is not None]
    # np.mean([]) is nan in the official script; the paper prints such files as 0.00
    f1 = sum(scored) / len(scored) if scored else 0.0
    return {"F1": f1}, per_item, notes
