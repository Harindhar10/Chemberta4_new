"""
Original file: https://github.com/USTC-StarTeam/ChemEval/blob/main/Textual/code%20evaluate/entity_extraction.py

Per row: set-F1 between the comma-separated gold entities and predicted entities
(spaces removed, lower-cased), after task-specific normalisation. File score = mean row F1.
"""
import re

chem_entity_dict = {
    "H ( 2 ) O ( 2 ), SiO ( 2 )": "H2O2, SiO2",
    "4 - hydroxy - 1 - ( 3 - pyridyl ) - 1 - butanone (HPB)": "HPB",
    "side chains of compound ( - ) - 1a (SCH 900229)": "SCH 900229",
    "nitric oxide (( . ) NO)": "( . ) NO",
    "4 - hydroxy - 1 - ( 3 - pyridyl ) - 1 - butanone": "HPB",
    "side chains of compound ( - ) - 1a": "SCH 900229",
    "nitric oxide": "( . ) NO",
    "HAND - SANT - SLIDE": "HSS",
    "glucose - dependent insulinotropic polypeptide": "GIP",
    "monoacylglycerol lipase": "MAGL",
    "short - chain fatty acid": "SCFA",
    "total polyphenols": "TP",
    "structure activity relationships": "SAR",
    " life and octanol - water distribution coefficient": "log D",
    "glycyrrhetinic acid": "GA",
    "Lysyl oxidase": "LO",
    "Manganese": "Mn",
}
relation_dict = {
    "tranexamic acid (tAMCA)": "tAMCA",
    "thrombotic microangiopathy (TMA)": "TMA",
    "trimethaphan (TMP)": "TMP",
    "prostaglandin E1 (PGE1)": "PGE1",
    "calcium chloride (CaCl(2))": "CaCl(2)",
    "thoracic aortic aneurysm (TAA)": "TAA",
    "tranexamic acid": "tAMCA",
    "thrombotic microangiopathy": "TMA",
    "trimethaphan": "TMP",
    "prostaglandin E1": "PGE1",
    "calcium chloride": "CaCl(2)",
    "thoracic aortic aneurysm": "TAA",
    "counter cyanide": "CN",
    "acetylcholine": "ACh",
    "organophosphorus": "OP",
    "diisopropylfluorophosphate": "DFP",
    "acetylcholinesterases": "AChEs",
    "butyrylcholinesterases": "BChEs",
    "N-methyl-D-aspartate": "NMDA",
    "venous thromboembolism": "VTE",
    "antiepileptic drug": "AED",
    "Carbamazepine": "CBZ",
    "gamma-Vinyl GABA": "GVG",
    "Parkinson's disease": "PD",
    "metalloproteinase": "ADAM",
    "metalloproteinases": "MMPs",
}
additive_dict = {
    "pivalic acid (PivOH)": "PivOH",
    "2,2,6,6-tetramethylpiperidinooxy (TEMPO)": "TEMPO",
    "pivalic acid": "PivOH",
    "2,2,6,6-tetramethylpiperidinooxy": "TEMPO",
}
solvent_dict = {
    "N,N-dimethylformamide (DMF)": "DMF",
    "1,1,1,3,3,3-hexafluoroisopropanol (HFIP)": "HFIP",
    "N,N-dimethylformamide": "DMF",
    "1,1,1,3,3,3-hexafluoroisopropanol": "HFIP",
}


def calculate_f1_score(true_entities, predicted_entities):
    true_entities = set(true_entities.replace(" ", "").split(","))
    predicted_entities = set(predicted_entities.replace(" ", "").split(","))
    tp = len(true_entities & predicted_entities)
    precision = tp / len(predicted_entities) if predicted_entities else 0
    recall = tp / len(true_entities) if true_entities else 0
    return 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0


def _normalise(name, gold, pre):
    if "化学命名实体识别" in name or "Chemical_Named_Entity_Recognition" in name:
        for k, v in chem_entity_dict.items():
            gold, pre = gold.replace(k, v), pre.replace(k, v)
    if "化学实体关系分类" in name or "Chemical_Entity_Relationship_Classification" in name:
        for k, v in relation_dict.items():
            gold, pre = gold.replace(k, v), pre.replace(k, v)
    if "合成反应添加剂抽取" in name or "thetic_Reaction_Additive_Extraction" in name:
        for k, v in additive_dict.items():
            gold, pre = gold.replace(k, v), pre.replace(k, v)
    if "合成反应溶剂抽取" in name or "Synthetic_Reaction_Solvent_Extraction" in name:
        for k, v in solvent_dict.items():
            gold, pre = gold.replace(k, v), pre.replace(k, v)
    if ("催化类型抽取" in name or "Catalysis_Type_Extraction" in name
            or "化学反应类型识别归纳" in name or "Reaction_Type_Recognition_and_Induction" in name):
        pre = pre.replace("reactions", "").replace("reaction", "").replace(",", ".")
        gold = gold.replace("reactions", "").replace("reaction", "").replace(",", ".")
    if "合成反应温度抽取" in name or "Reaction_Temperature_Extraction" in name:
        pre = (pre.replace("℃", "").replace("°C", "").replace("degrees Celsius", "")
               .replace("degrees Celsius.", ""))
        gold = gold.replace("℃", "").replace("°C", "")
    if "合成反应时间抽取" in name:
        pre = pre.replace("hours", "").replace("hour", "").replace("h", "").replace(".0", "")
        if " min" in pre:
            try:
                pre = str(float(pre.replace("min", "").strip()) / 60).replace(".0", "")
            except ValueError:
                match = re.search(r"(\d+) min", pre)
                if match:
                    pre = match.group(1).replace(".0", "")
        gold = gold.replace("h", "")
    if "产率性能抽取" in name:
        pre = (pre.replace("answer:", "").replace("percent", "%").replace("% to ", "-")
               .replace("%-", "-"))
    return gold, pre


def entity_extract(golds, preds, name):
    per_item = []
    for gold, pre in zip(golds, preds):
        gold, pre = _normalise(name, str(gold), str(pre))   # official: pre = str(answer)
        per_item.append({"F1": calculate_f1_score(gold.lower(), pre.lower())})
    f1 = sum(x["F1"] for x in per_item) / len(per_item) if per_item else 0.0
    return {"F1": f1}, per_item
