"""
LLM-judged tasks ("LLM Score", plus the judge-extracted MC / TF / fill-in-the-blank tasks).

Original files:
  Text prompts       : Textual/LLM evaluate/1_prompt_chem.py
  Text AKQA scoring  : Textual/LLM evaluate/2_L1_task_eval.py   (选择 / 判断 / 填空 / 计算 / 简答)
  Text other scoring : Textual/LLM evaluate/3_other_task_eval.py (摘要, 提纲, 性质描述, 合成路径, 中间体)
  Image prompts      : Multimodel/1_prompt_chem/2抽取答案/0-套prompt.py
  Image scoring      : Multimodel/3_code_evaluate/jiping.py

Scoring rules (per file):
  Text MC / TF   : judge extracts the option / 正确-错误 -> exact match with gold, over ALL rows
  Text FB        : judge gives a 0-1 score; mean over rows where a number was found
  Text SA / Calc : judge gives 1-5; (s-1)/4 averaged over rows where a number was found
  Text others    : judge gives 1-5 (unparsable -> 1); (s-1)/4 averaged over ALL rows
  Image score    : judge gives 1-5 (missing -> 0); sum / (5 * n)       <- note: s/5, not (s-1)/4
  Image FB       : mean of the judge's 0-1 score over all rows
  Image MFR/CRER : share of rows the judge marked "正确"
All scores are fractions in [0, 1]; the paper prints them x100.
"""
import json
import os
import re

from chemberta4.tasks.chemeval.scoring.names_text import route_name

_TEMPLATES = None


def templates():
    global _TEMPLATES
    if _TEMPLATES is None:
        path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "judge_prompts.json")
        with open(path, encoding="utf-8") as f:
            _TEMPLATES = json.load(f)["templates"]
    return _TEMPLATES


# ---------------------------------------------------------------------------
# Text split
# ---------------------------------------------------------------------------

def _clean_text_answer(ans):
    """1_prompt_chem.py: <ret>/<end> clean-up, keep only what follows </think>."""
    if ans is None:
        return None
    if isinstance(ans, list):
        ans = ans[0] if ans else ""
    ans = str(ans).replace("<ret>", "\n").replace("<end>", "")
    idx = ans.find("</think>")
    if idx != -1:
        return ans[idx + len("</think>"):]
    if "<think>" in ans:
        return None          # unfinished reasoning -> no answer
    return ans


def text_template_key(filename):
    c = route_name(filename)
    if "单步合成" in c:
        return "template_danbulujing"
    if "多步合成" in c:
        return "template_duobulujing"
    if "反应中间体" in c:
        return "template_fanyingzhongjianti"
    if "论文摘要" in c:
        return "template_zhaiyao"
    if "物理化学性质" in c:
        return "template_xingzhi"
    if "提纲" in c:
        return "template_tigang"
    if "FillBlank" in c or "填空" in c:
        return "template_fillblank"
    if "MultipleChoice" in c or "选择" in c or "选题" in c:
        return "template_choice"
    if "TrueFalse" in c or "判断" in c:
        return "template_trueflase"
    if "ShortAnswer" in c or "简答" in c or "名词解释" in c:
        return "template_score"
    if "CalculationQuestions" in c or "计算" in c:
        return "template_calculate"
    raise ValueError(f"no judge template for {filename}")


def build_text_prompt(item):
    key = text_template_key(item.filename)
    tpl = templates()[key]
    ans = _clean_text_answer(item.answer)
    if key == "template_fillblank":
        q = item.query or ""
        find = "接下来是需要你回答的问题：" if "接下来是需要你回答的问题：" in q else "Please answer the following questions:"
        question = q[q.rfind(find):].replace(find, "")
        return tpl.format(question, ans, item.gold)
    if key in ("template_choice", "template_trueflase"):
        return tpl.format(ans)
    return tpl.format(ans, item.gold)


def _extract_final_score(reply):
    """2_L1_task_eval.py: last number anywhere in the judge reply."""
    match = re.findall(r"\d+\.?\d*", reply)
    return float(match[-1]) if match else None


def _extract_score(reply):
    """3_other_task_eval.py: 1-5 after <最终得分>, else the last standalone 1-5."""
    match = re.search(r"<最终得分>\D*?([1-5])", reply)
    if match:
        return int(match.group(1))
    match = re.search(r"\b[1-5]\b(?=\D*$)", reply)
    return float(match.group()) if match else None


def _norm_choice(s):
    for t in ("<最终答案>", "\n", ",", " ", "<最终选项>", "和", "、", "*", ";"):
        s = s.replace(t, "")
    return s


def _norm_tf_gold(s):
    return (s.replace("对", "正确").replace("错", "错误").replace("错误误", "错误")
            .replace("Incorrect", "错误").replace("Correct", "正确"))


def score_text_file(filename, golds, replies):
    """Returns (metrics, per_item, notes) for one text file given the judge replies."""
    name = route_name(filename)
    notes = []
    missing = sum(r is None for r in replies)
    if missing:
        notes.append(f"{missing} judge call(s) failed")

    is_l1 = any(k in name for k in ("选择", "判断", "填空", "计算", "简答",
                                    "MultipleChoice", "TrueFalse", "FillBlank",
                                    "ShortAnswer", "CalculationQuestions"))
    per_item = []

    if is_l1 and ("选择" in name or "MultipleChoice" in name or "判断" in name or "TrueFalse" in name):
        is_mc = "选择" in name or "MultipleChoice" in name
        for gold, reply in zip(golds, replies):
            if is_mc:
                pred = _norm_choice(reply) if reply is not None else None
                target = _norm_choice(str(gold))
            else:
                if reply is None or ("正确" in reply) == ("错误" in reply):
                    pred = None          # both or neither -> undecided
                else:
                    pred = "正确" if "正确" in reply else "错误"
                target = _norm_tf_gold(str(gold))
            per_item.append({"Accuracy": int(pred is not None and pred == target), "pred": pred})
        n = len(per_item)
        return {"Accuracy": sum(x["Accuracy"] for x in per_item) / n if n else 0.0}, per_item, notes

    if is_l1:        # 填空 / 计算 / 简答
        is_fb = "填空" in name or "FillBlank" in name
        for reply in replies:
            s = _extract_final_score(reply) if reply is not None else None
            if s is not None and not is_fb:
                s = (s - 1) / 4
            per_item.append({"LLM Score": s})
        scored = [x["LLM Score"] for x in per_item if x["LLM Score"] is not None]
        if len(scored) < len(per_item):
            notes.append(f"{len(per_item) - len(scored)} row(s) without a judge score are excluded "
                         f"(as in 2_L1_task_eval.py)")
        return {"LLM Score": sum(scored) / len(scored) if scored else 0.0}, per_item, notes

    # 3_other_task_eval.py
    for reply in replies:
        s = _extract_score(str(reply)) if reply is not None else None
        s = 1 if s is None else s
        per_item.append({"LLM Score": (s - 1) / 4})
    n = len(per_item)
    return {"LLM Score": sum(x["LLM Score"] for x in per_item) / n if n else 0.0}, per_item, notes


# ---------------------------------------------------------------------------
# Multimodal split
# ---------------------------------------------------------------------------

_ANSWER_ONLY = {"template_choice", "template_trueflase", "template_sm", "template_se", "template_F",
                "template_I", "template_fenlei", "template_huigui", "template_chj", "template_cw",
                "template_dw", "template_pt", "template_sj", "template_rj", "template_SIDER",
                "template_hecheng"}


def _clean_image_answer(ans):
    """0-套prompt.py clean-up."""
    ans = "None" if ans is None else str(ans)
    ans = ans.replace("<ret>", "\n").replace("<end>", "")
    header = "<|start_header_id|>assistant<|end_header_id|>\n\n"
    if header in ans:
        ans = ans[ans.find(header):].replace(header, "").replace("<|eot_id|>", "")
    return ans


def build_image_prompt(item, template_key):
    tpl = templates()[template_key]
    ans = _clean_image_answer(item.answer)
    if template_key == "template_fillblank":
        return tpl.format(item.query, ans, item.gold)
    if template_key in _ANSWER_ONLY:
        return tpl.format(ans)
    return tpl.format(ans, item.gold)


def _leading_number(v):
    match = re.match(r"\s*([-+]?\d*\.?\d+)", v)
    return float(match.group(1)) if match else None


def jiping(mode, answers):
    """jiping.py on the Before_rating answers (already through the reagent extractor)."""
    per_item = []
    for a in answers:
        if mode == "recognition":
            per_item.append({"Accuracy": int(a == "正确")})
        elif mode == "fillblank":
            if isinstance(a, (int, float)) and not isinstance(a, bool):
                v = float(a)
            elif isinstance(a, str):
                v = _leading_number(a) or 0.0     # official: `res += answer` (crashes on text)
            else:
                v = 0.0
            per_item.append({"Accuracy": v})
        else:
            if isinstance(a, (int, float)) and not isinstance(a, bool):
                s = float(a)
            elif isinstance(a, str) and a[:1].isdigit():
                s = int(a[0])                     # official: int(answer[0])
            else:
                s = 0                             # official: None -> 0
            per_item.append({"LLM Score": s / 5})
    key = "LLM Score" if mode == "score" else "Accuracy"
    n = len(per_item)
    return {key: sum(x[key] for x in per_item) / n if n else 0.0}, per_item
