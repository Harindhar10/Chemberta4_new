"""Rule-based answer extraction for the TEXT split.

Mirrors the official Textual/code evaluate/2_Extract.py:
  1. split_jsonl_by_filename() puts every task file into an evaluator folder
     (classification, regression, molecule_design_S, ...)       -> text_file_class()
  2. extract_answer() picks an extractor from substrings of "<folder>\\<file name>"
                                                                 -> extract_answer_from_text()
Each extractor returns the answer exactly as the official script would write it to the
"answer" field of the .jsonl that the evaluators read.
"""
import ast
import re

from chemberta4.tasks.chemeval.scoring.names_text import route_name


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _find_last_abcd(text):
    if isinstance(text, list):
        text = " ".join(text)
    if text is None:
        return None
    matches = re.findall(r"[ABCD]", text)
    return matches[-1] if matches else None


def _extract_balanced_json(s):
    start = s.find("{")
    if start == -1:
        return None
    count = 0
    for i in range(start, len(s)):
        if s[i] == "{":
            count += 1
        elif s[i] == "}":
            count -= 1
        if count == 0:
            return s[start:i + 1]
    return None


_BIN_OPS = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
    ast.FloorDiv: lambda a, b: a // b,
    ast.Mod: lambda a, b: a % b,
}


def _ev(node):
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.List):
        return [_ev(e) for e in node.elts]
    if isinstance(node, ast.Tuple):
        return tuple(_ev(e) for e in node.elts)
    if isinstance(node, ast.Set):
        return {_ev(e) for e in node.elts}
    if isinstance(node, ast.Dict):
        return {_ev(k): _ev(v) for k, v in zip(node.keys, node.values)}
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        v = _ev(node.operand)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return -v if isinstance(node.op, ast.USub) else +v
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        a, b = _ev(node.left), _ev(node.right)
        if all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in (a, b)):
            return _BIN_OPS[type(node.op)](a, b)
    raise ValueError("not a plain literal / arithmetic expression")


def _safe_eval(s):
    """Stand-in for the official scripts' eval(): same result for literals and number
    arithmetic (eval("10-20") == -10, eval("[1, 2]") == [1, 2]), raises for anything else
    (names, calls, ...) exactly where eval would raise NameError -- but never runs code."""
    if not isinstance(s, str):
        raise TypeError("eval() arg must be a string")
    return _ev(ast.parse(s.strip(" \t"), mode="eval").body)


# Reasoning-model wrappers: (open tag, close tag) pairs.
_THINK_TAGS = [("<|think_start|>", "<|think_end|>"), ("<think>", "</think>")]
_ANSWER_TAGS = [("<|answer_start|>", "<|answer_end|>"), ("<answer_start>", "<answer_end>")]


def _strip_reasoning(answer):
    """Drop the reasoning block and keep only the final answer text.

    - <|answer_start|>X<|answer_end|>  -> X  (missing end tag: everything after start)
    - <think>...</think>X              -> X
    - think opened but never closed    -> None (output cut off mid-reasoning: no answer)
    Non-strings and outputs without these tags are returned unchanged.
    """
    if not isinstance(answer, str):
        return answer
    for start, end in _ANSWER_TAGS:
        if start in answer:
            answer = answer.split(start, 1)[1]
            return answer.split(end, 1)[0].strip()
    for start, end in _THINK_TAGS:
        if end in answer:
            return answer.rsplit(end, 1)[1].strip()
        if start in answer:
            return None
    return answer


# ---------------------------------------------------------------------------
# Sub-extractors (one per type, each works on a single answer)
# ---------------------------------------------------------------------------

def _reagent_extract_answer(file_name, answer):
    if "ifly_Chem_IE" in file_name:
        return answer

    if isinstance(answer, dict):
        answer = "".join(str(v) for v in answer.values())
    elif isinstance(answer, list):
        answer = ".".join(str(a) for a in answer)
    else:
        answer = str(answer)

    answer = (answer.replace("\n", "").replace("\\", "").replace("'", '"')
              .replace("assistant", "answer").replace(": ", ":")
              .replace('"answer":"{"answer"', '"answer"'))

    if "query" in answer:
        answer = answer[:answer.find("query") - 5]

    if '"answer":"' in answer:
        start = answer.find('"answer":"') + len('"answer":"')
        end = answer.rfind('"', start)
        answer = answer[start:] if end == -1 else answer[start:end]
    elif '"answer":[' in answer:
        start = answer.find('"answer":[') + len('"answer":[')
        end = answer.find(']"}', start)
        answer = answer[start - 1:] if end == -1 else answer[start - 1:end + 1]

    # <SMILES> ... </SMILES>
    if "<SMILES>" in answer and "</SMILES>" in answer:
        start = answer.find("<SMILES>") + len("<SMILES>") + 2
        end = answer.find("</SMILES>") - 2
        answer = answer[start - 1:end + 1]
    if "is:" in answer and "</SMILES>" in answer:
        start = answer.find("is:") + len("is:") + 1
        end = answer.find("</SMILES>") - 2
        answer = answer[start - 1:end + 1]

    try:
        answer = _safe_eval(answer)
    except Exception:
        answer = answer.replace('"', "").replace("{", "").replace("}", "")

    if (isinstance(answer, str) and answer and answer[0] == "[" and answer[-1] == "]"
            and answer.count("[") == 1 and answer.count("]") == 1):
        answer = answer[1:-1].replace(",", ".").split(".")
    if isinstance(answer, dict):
        answer = "".join(str(v) for v in answer.values())
    if isinstance(answer, set):
        answer = ", ".join(str(v) for v in answer)

    return answer


def _avg_extract_answer(answer):
    # The official script drops non-string rows from the output file entirely (the append
    # sits inside the else-branch); we keep them as "no answer" so n stays the file size.
    if not isinstance(answer, str):
        return None
    numbers = re.findall(r"[-+]?\d*\.?\d+", answer.replace("-", " "))
    if not numbers:
        return None
    numbers = [float(n) for n in numbers]
    return sum(numbers) / len(numbers)


def _sider_extract_answer(answer):
    if not isinstance(answer, str):
        return answer

    data = (answer.replace("\\n", "").replace("\\", "").replace("{{", "{")
            .replace("// Placeholder as we do not have data to predict", "")
            .replace("// This is the specific question asked", "")
            .replace("// Based on the specific question asked ", "")
            .replace("// Hypothetical answer to the specific question asked", "")
            .replace("// Speculative answer based on the original question ", "")
            .replace("// As per the specific question asked about renal and urinary disorders.", "")
            .replace("// Hypothetical prediction", "")
            .replace("// Hypothetical answer based on the question", "")
            .replace("based on the question", "")
            .replace("```", "")
            .replace("<end>", "")
            .replace('}"}', "}}")
            .replace('"{', "{"))

    json_str = _extract_balanced_json(data)
    if not json_str:
        return data
    try:
        parsed = ast.literal_eval(json_str)
    except Exception:
        return json_str
    if isinstance(parsed, dict) and "answer" in parsed:
        return parsed["answer"]
    return parsed


def _class_extract_answer(file_name, answer):
    if ("选择" in file_name or "Multiple_Choice" in file_name
            or "MMLU" in file_name or "SciQ" in file_name):
        return _find_last_abcd(answer)

    if isinstance(answer, list):
        answer = answer[0]
    if answer is not None and not isinstance(answer, str):
        answer = str(answer)
    data = answer.lower() if answer is not None else "null"

    if "query" in data:
        data = data[:answer.find("query")]

    if "yes" in data and "no" in data:
        return None
    if "yes" in data:
        return "Yes"
    if "no" in data:
        return "No"
    return None


def _last_number(text):
    match = re.search(r"[-+]?\d*\.?\d+(?=\D*$)", text)
    return float(match.group()) if match else None


def _reg_extract_answer(answer):
    if isinstance(answer, str):
        return _last_number(answer)
    if isinstance(answer, list) and answer:
        return _last_number(str(answer[0]))
    if isinstance(answer, (int, float)) and not isinstance(answer, bool):
        return float(answer)
    return None


def _mol_extract_answer(answer):
    if isinstance(answer, list):
        answer = answer[0]
    elif answer is not None:
        answer = (answer.replace(" ", "").replace("\n", "").replace("'", '"')
                  .replace('{"answer":"{"answer":"', '{"answer":"')
                  .replace("\\", "").replace(":", "").replace('""', '"'))

        if '"answer"' in answer:
            start = answer.find('"answer"') + len('"answer"')
            end = answer.rfind('"}', start)
            answer = answer[start:] if end == -1 else answer[start:end]
        elif "is" in answer:
            start = answer.find("is") + len("is")
            end = answer.find(".", start)
            answer = answer[start:] if end == -1 else answer[start:end]

    try:
        answer = _safe_eval(answer)
    except Exception:
        if isinstance(answer, str):
            answer = answer.replace('"', "")

    if isinstance(answer, list) and len(answer) == 1:
        answer = answer[0]

    if isinstance(answer, str):
        answer = answer.replace("Theansweryoujudge", "")
    elif isinstance(answer, (int, float)):
        # official script crashes on this (calls .replace on a number); keep the text instead
        answer = str(answer)
    return answer


def _gen_extract_answer(answer):
    if answer is None:
        return None
    if isinstance(answer, list):
        answer = ".".join(str(a) for a in answer)
    answer = str(answer)

    answer = (answer.replace("\n", "").replace("\\", "").replace("'", '"')
              .replace("assistant", "answer").replace(": ", ":")
              .replace('{"answer":"{"answer":"', '{"answer":"'))

    if '"answer":"' in answer:
        start = answer.find('"answer":"') + len('"answer":"')
        end = answer.find('"', start)
        answer = answer[start:] if end == -1 else answer[start:end]
    elif '"answer":' in answer:
        start = answer.find('"answer":') + len('"answer":')
        answer = answer[start:]

    try:
        return str(_safe_eval(answer))
    except Exception:
        return answer.replace('"', "").replace("    ", "")


def _gen_gold(gold):
    if isinstance(gold, list):
        return ".".join(gold)
    return str(gold).replace("['", "").replace("']", "")


# ---------------------------------------------------------------------------
# Routing (same substring checks, same order as the official scripts)
# ---------------------------------------------------------------------------

def text_file_class(filename):
    """Evaluator folder for a text task (2_Extract.py: split_jsonl_by_filename)."""
    f = route_name(filename)
    if "Chemical_Literature_Topic_Classification" in f or "BBBP" in f or "ClinTox" in f or "HIV" in f or "分子性质分类预测极性" in f or "Molecular_Property_Classification_Polarity" in f or "产率预测" in f or "Product_Yield_Prediction" in f or "Reaction_Type_Recognition_and_Induction" in f or "化学文献主题分类" in f:
        return "classification"
    if "ESOL" in f or "HOMO" in f or "Lipo" in f or "LUMO" in f or "分子性质回归预测极性" in f or "Molecular_Property_Regression_Polarity" in f or "熔点" in f or "Melting_Point" in f or "沸点" in f or "Boiling_Point" in f or "合成难度评估" in f or "Synthetic_Difficulty_Evaluation" in f or "反应温度推荐" in f or "Reaction_Temperature_Recommendation" in f or "反应时间推荐" in f or "Reaction_Time_Recommendation" in f:
        return "regression"
    if "SMILES_test" in f or "SMILES_Conversion" in f or "SMILES与SELFIES互译" in f or "SMILES_to_SELFIES" in f:
        return "molecule_design_S"
    if "分子式_test" in f or "Formula_test" in f:
        return "molecule_design_F"
    if "IUPAC_test" in f or "IUPAC_Conversion" in f or "SMILES转IUPAC" in f:
        return "molecule_design_I"
    if "基于文本描述生成分子名称" in f or "Molecular_Name_Generation_from_Text_Description" in f:
        return "molecule_design"
    if "SIDER" in f:
        return "sider"
    if "命名实体识别" in f or "Chemical_Named_Entity_Recognition" in f or "产率性能抽取" in f or "Yield_Extraction" in f or "催化类型抽取" in f or "Catalysis_Type_Extraction" in f or "化学反应类型识别归纳" in f or "Reaction_Type_Recognition_and_Induction" in f or "反应时间抽取" in f or "Reaction_Time_Extraction" in f or "合成反应添加剂抽取" in f or "thetic_Reaction_Additive_Extraction" in f or "反应温度抽取" in f or "Reaction_Temperature_Extraction" in f or "反应溶剂抽取" in f or "Synthetic_Reaction_Solvent_Extraction" in f or "表征手段抽取" in f or "Characterization_Method_Extraction" in f:
        return "entrty_extraction"   # (sic) folder name used by the official scripts
    if "实体关系分类" in f or "Chemical_Entity_Relationship_Classification" in f:
        return "relation_extraction"
    if "合成反应产物抽取" in f or "Reaction_Product_Extraction" in f or "合成反应底物抽取" in f or "Synthetic_Reaction_Substrate_Extraction" in f:
        return "entity_recognition"
    if "反应产物预测" in f or "Reaction_Product_Prediction" in f or "反应底物推荐" in f or "Substrate_Recommendation" in f or "配体推荐" in f or "Ligand_Recommendation" in f or "溶剂推荐" in f or "Solvent_Recommendation" in f or "试剂推荐" in f or "Reagent_Recommendation" in f or "催化剂推荐" in f or "Catalyst_Recommendation" in f:
        return "reagent_selection"
    if "反应活化能刻画" in f or "Reaction_Rate_Prediction" in f:
        return "Reaction_Rate_Prediction"
    if "描述分子的物理化学性质" in f or "Physicochemical_Property_Prediction_from_Molecular_Structure" in f or "填空任务" in f or "选择任务" in f or "判断任务" in f or "True_False_Task" in f or "Multiple_Choice" in f or "Fill-in-the-Blank_Task" in f or "简答任务" in f or "Short_Answer_Task" in f or "计算任务" in f or "Calculation_Task" in f or "合成路径推荐" in f or "Synthetic_Pathway_Recommendation" in f or "反应中间体推导" in f or "Intermediate_Derivation_test" in f or "化学论文摘要生成" in f or "Chemical_Paper_Abstract_Generation" in f or "研究内容提纲生成" in f or "Research_Outline_Generation" in f:
        return "Before_rating"       # scored by the LLM judge (Textual/LLM evaluate)
    raise ValueError(f"{filename} does not match any evaluator")


def extract_answer_from_text(item):
    """Return (answer, gold, file_class) for one text Item, as 2_Extract.py writes them."""
    file_class = text_file_class(item.filename)
    f = file_class + "\\" + route_name(item.filename)   # the path extract_answer() sees
    ans, gold = _strip_reasoning(item.answer), item.gold

    if "评分前" in f or "Before_rating" in f or "判断" in f or "True_False_Task" in f:
        return _reagent_extract_answer(f, ans), gold, file_class

    if ("反应时间推荐" in f or "Reaction_Time_Recommendation" in f
            or "反应温度推荐" in f or "Reaction_Temperature_Recommendation" in f):
        return _avg_extract_answer(ans), gold, file_class

    if "SIDER" in f:
        return _sider_extract_answer(ans), gold, file_class

    if (("分类" in f and "关系抽取" not in f and "化学文献主题分类" not in f and "化学实体" not in f)
            and "判断" not in f
            or "classification" in f and "化学文献主题分类" not in f and "relation_extraction" not in f
            and "Reaction_Type_Recognition_and_Induction" not in f and "True_False_Task" not in f
            and "Chemical_Literature_Topic_Classification" not in f):
        return _class_extract_answer(f, ans), gold, file_class

    if "regression" in f:
        gold = _reg_extract_answer(gold) if isinstance(gold, str) else gold
        return _reg_extract_answer(ans), gold, file_class

    if ("试剂" in f or "reagent" in f or "Reagent" in f or "抽取" in f
            or "extraction" in f or "Extraction" in f):
        return _reagent_extract_answer(f, ans), gold, file_class

    if ("基于分子结构描述分子的物理化学性质" in f or "简答任务" in f or "化学反应类型识别归纳" in f
            or "生成" in f or "计算任务" in f or "化学论文摘要生成" in f or "研究内容提纲生成" in f
            or "化学文献主题分类" in f or "化学实体关系" in f
            or "Molecular_Name_Generation_from_Text_Description" in f or "Short_Answer_Task" in f
            or "Reaction_Type_Recognition_and_Induction" in f or "Generation" in f
            or "Calculation_Task" in f or "Chemical_Paper_Abstract_Generation" in f
            or "Research_Outline_Generation" in f or "Chemical_Literature_Topic_Classification" in f):
        return _gen_extract_answer(ans), _gen_gold(gold), file_class

    if "分子" in f or "Molecular" in f or "molecule" in f:
        return _mol_extract_answer(ans), gold, file_class

    # Reaction_Rate_Prediction: no extractor matches, the evaluator reads the raw answer
    return ans, gold, file_class