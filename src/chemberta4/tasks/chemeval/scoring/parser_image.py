"""Answer extraction for the MULTIMODAL split.

The official multimodal pipeline has two extraction stages:
  1. 2_LLM_evaluate/.../1extract_data.py : parse the GPT-4o judge reply
     (<最终选项> / <最终得分> / <最终结果> / <抽取结果>)          -> parse_judge_reply()
  2. 3_code_evaluate/1Extract.py         : the same rule-based extractors as the text split,
     but several of them differ in detail (listed below)          -> extract_answer_from_image()

Differences from the text extractors (utils/parser.py), all taken from 1Extract.py:
  * SIDER : JSON taken from the first "{" to the first "}" (not a balanced match)
  * mol   : list answers are joined with "", None/"None" become "", and the end of the
            "answer" value is searched with find('"') instead of rfind('"}')
  * reagent : no set -> string conversion
  * reg   : a non-string, non-None answer gives no number
"""
import ast
import re

from chemberta4.tasks.chemeval.scoring.parser_text import (_avg_extract_answer, _class_extract_answer, _gen_extract_answer,
                          _reg_extract_answer, _safe_eval)


# ---------------------------------------------------------------------------
# Stage 1: judge reply -> answer string   (1extract_data.py)
# ---------------------------------------------------------------------------

_KEYS = ["<最终结果>", "<抽取结果>", "<最终选项>", "<最终得分>"]


def _sections(text):
    out = {}
    for key in _KEYS:
        match = re.search(rf"{key}\**\s*(.*?)(?=\n<|$)", text, re.DOTALL)
        if match:
            out[key] = match.group(1).strip()
    return out


def _extract_chemical_and_values(text):
    if text in ["None", "none"]:
        return "None"
    json_matches = re.findall(r'{"反应物": "(.*?)", "条件": "(.*?)", "产物": "(.*?)"}', text)
    if json_matches:
        return list(json_matches[0])
    value_matches = re.findall(
        r"([+-]?\d*\.\d+|\d+)(?=\s*([A-Za-z\(\)°\%\^]*|\s*\w+\s*|\s*MPa\^1/2)?)", text)
    if value_matches:
        return list(value_matches[0])          # a (number, unit) tuple, stored as a JSON list
    chemical_matches = re.findall(r"[A-Za-z0-9\(\)\=\.\-\+]+", text)
    if chemical_matches:
        return chemical_matches[0]
    return None


def parse_judge_reply(reply):
    """The answer field 1extract_data.py writes for one judge reply."""
    if reply is None:
        return None
    sec = _sections(reply)
    if sec:
        for key in ("<最终选项>", "<最终得分>", "<最终结果>", "<抽取结果>"):
            if key in sec:
                return sec[key]
    return _extract_chemical_and_values(reply)


# ---------------------------------------------------------------------------
# Stage 2: 1Extract.py extractors that differ from the text split
# ---------------------------------------------------------------------------

def _mm_reagent_extract_answer(answer):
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
    return answer


def _mm_sider_extract_answer(answer):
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
    start, end = data.find("{"), data.find("}")
    if start == -1 or end == -1:
        # official script silently DROPS such rows (append inside the if); we keep them as
        # "no answer" so the denominator stays the file size
        return None
    chunk = data[start:end + 1]
    try:
        parsed = ast.literal_eval(chunk)
    except Exception:
        try:
            parsed = ast.literal_eval(chunk + "}")
        except Exception:
            parsed = chunk
    if isinstance(parsed, dict) and "answer" in parsed:
        return parsed["answer"]
    return parsed


def _mm_reg_extract_answer(answer):
    if isinstance(answer, str):
        return _reg_extract_answer(answer)
    return None


def _mm_mol_extract_answer(answer):
    if isinstance(answer, list):
        answer = "".join(str(a) for a in answer)
    if answer is None or answer == "None":
        answer = ""
    answer = str(answer)
    answer = (answer.replace(" ", "").replace("\n", "").replace("'", '"')
              .replace('{"answer":"{"answer":"', '{"answer":"')
              .replace("\\", "").replace(":", "").replace('""', '"'))
    if '"answer"' in answer:
        start = answer.find('"answer"') + len('"answer"')
        end = answer.find('"', start)
        answer = answer[start:] if end == -1 else answer[start:end]
    elif "is" in answer:
        start = answer.find("is") + len("is")
        end = answer.find(".", start)
        answer = answer[start:] if end == -1 else answer[start:end]
    try:
        answer = _safe_eval(answer)
    except Exception:
        answer = answer.replace('"', "")
    if isinstance(answer, str):
        return answer.replace("Theansweryoujudge", "")
    return None     # official: .replace() on a non-string fails -> answer None


def extract_answer_from_image(folder, file_path, answer):
    """1Extract.py extract_answer(): `folder` is the evaluator folder from IMAGE_ROUTE."""
    f = folder + "\\" + file_path
    if "评分前" in f or "Before_rating" in f or "判断" in f or "True_False_Task" in f:
        return _mm_reagent_extract_answer(answer)
    if ("反应时间推荐" in f or "Reaction_Time_Recommendation" in f
            or "反应温度推荐" in f or "Reaction_Temperature_Recommendation" in f):
        return _avg_extract_answer(answer)
    if "SIDER" in f:
        return _mm_sider_extract_answer(answer)
    if (("分类" in f and "关系分类" not in f and "关系抽取" not in f and "化学文献主题分类" not in f
         and "判断" not in f)
            or ("classification" in f and "化学文献主题分类" not in f and "relation_extraction" not in f
                and "Reaction_Type_Recognition_and_Induction" not in f and "True_False_Task" not in f
                and "Chemical_Literature_Topic_Classification" not in f)):
        return _class_extract_answer(f, answer)
    if "regression" in f:
        return _mm_reg_extract_answer(answer)
    if ("试剂" in f or "reagent" in f or "Reagent" in f or "抽取" in f
            or "extraction" in f or "Extraction" in f):
        return _mm_reagent_extract_answer(answer)
    if ("基于分子结构描述分子的物理化学性质" in f or "简答任务" in f or "化学反应类型识别归纳" in f
            or "生成" in f or "计算任务" in f or "化学论文摘要生成" in f or "研究内容提纲生成" in f
            or "化学文献主题分类" in f or "Molecular_Name_Generation_from_Text_Description" in f
            or "Short_Answer_Task" in f or "Reaction_Type_Recognition_and_Induction" in f
            or "Generation" in f or "Calculation_Task" in f or "Chemical_Paper_Abstract_Generation" in f
            or "Research_Outline_Generation" in f or "Chemical_Literature_Topic_Classification" in f):
        return _gen_extract_answer(answer)
    if "分子" in f or "Molecular" in f or "molecule" in f:
        return _mm_mol_extract_answer(answer)
    return answer
