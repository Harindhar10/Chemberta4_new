"""Routes one task file to its metric (utils/individual_metrics/*), the same way the official
3_Evaluate.py (text) / 2Evaluate.py (multimodal) do: by the evaluator folder the file name maps
to (parser_text.text_file_class / names_image.IMAGE_ROUTE).

Both entry points take the Items of ONE file (one shot setting) and return
    metrics  : {metric name: value}       (fractions; the paper prints most of them x100)
    notes    : list of strings            (anything that deviates from a plain run)
and fill `item.extracted`, `item.judge_output` and `item.scores` in place.
"""
from chemberta4.tasks.chemeval.scoring.metrics import (classify, entity_extraction, entity_recognition, llm_score,
                                      molecule_design_F, molecule_design_I, molecule_design_S,
                                      reagent_selection, regression, relation_extraction, sider)
from chemberta4.tasks.chemeval.scoring.metrics.Reaction_Rate_Prediction import reaction_rate
from chemberta4.tasks.chemeval.scoring.names_image import JIPING_MODE, resolve_image_route
from chemberta4.tasks.chemeval.scoring.names_text import route_name
from chemberta4.tasks.chemeval.scoring.parser_text import extract_answer_from_text, text_file_class
from chemberta4.tasks.chemeval.scoring.parser_image import extract_answer_from_image, parse_judge_reply


def _attach(items, per_item):
    for it, scores in zip(items, per_item):
        it.scores = scores


def run_evaluator(folder, name, golds, answers, items, multimodal=False):
    """Call the evaluator of one folder. Returns (metrics, per_item, notes)."""
    notes = []
    if folder == "classification":
        metrics, per_item = classify.classification(golds, answers)
    elif folder == "regression":
        metrics, per_item = regression.regression(golds, answers, name, multimodal=multimodal)
    elif folder in ("molecule_design_S", "molecule_design"):
        metrics, per_item, notes = molecule_design_S.design_S(golds, answers, name, multimodal=multimodal)
    elif folder == "molecule_design_F":
        metrics, per_item = molecule_design_F.design_F(golds, answers, multimodal=multimodal)
    elif folder == "molecule_design_I":
        metrics, per_item, notes = molecule_design_I.design_I(golds, answers, [it.query for it in items])
    elif folder == "sider":
        metrics, per_item = sider.sider(golds, answers)
    elif folder == "entrty_extraction":
        metrics, per_item = entity_extraction.entity_extract(golds, answers, name)
    elif folder == "relation_extraction":
        metrics, per_item = relation_extraction.relation_extract(golds, answers)
    elif folder == "entity_recognition":
        metrics, per_item = entity_recognition.recognize(golds, answers)
    elif folder == "reagent_selection":
        metrics, per_item, notes = reagent_selection.select(golds, answers)
    elif folder == "Reaction_Rate_Prediction":
        metrics, per_item = reaction_rate(golds, answers)
    else:
        raise ValueError(f"unknown evaluator folder {folder!r}")
    return metrics, per_item, notes


# ---------------------------------------------------------------------------
# Text
# ---------------------------------------------------------------------------

def evaluate_text_file(filename, items, judge=None):
    folder = text_file_class(filename)

    if folder == "Before_rating":
        if judge is None:
            return None, ["LLM-judged task skipped (--skip-judge)"]
        replies = judge.ask_many([llm_score.build_text_prompt(it) for it in items])
        for it, r in zip(items, replies):
            it.judge_output = r
        metrics, per_item, notes = llm_score.score_text_file(filename, [it.gold for it in items], replies)
        _attach(items, per_item)
        return metrics, notes

    answers, golds = [], []
    for it in items:
        ans, gold, _ = extract_answer_from_text(it)
        it.extracted = ans
        answers.append(ans)
        golds.append(gold)
    if folder == "Reaction_Rate_Prediction":
        answers = [it.answer for it in items]       # official evaluator reads the raw answer

    metrics, per_item, notes = run_evaluator(folder, route_name(filename), golds, answers, items)
    _attach(items, per_item)
    return metrics, notes


# ---------------------------------------------------------------------------
# Multimodal
# ---------------------------------------------------------------------------

def evaluate_image_file(file_path, items, judge=None):
    """All `items` must share one route (the polarity file is split by img_name beforehand)."""
    folder, template_key = resolve_image_route(file_path, items[0].img_name)
    notes = []

    if judge is not None:
        replies = judge.ask_many([llm_score.build_image_prompt(it, template_key) for it in items])
        for it, r in zip(items, replies):
            it.judge_output = r
        missing = sum(r is None for r in replies)
        if missing:
            notes.append(f"{missing} judge call(s) failed")
        judged = [parse_judge_reply(r) for r in replies]
    elif folder == "Before_rating":
        return None, ["LLM-judged task skipped (--skip-judge)"]
    else:
        # The official pipeline always runs the GPT-4o extraction step first; without it we feed
        # the raw answer to the rule-based extractor, which is NOT comparable with the paper.
        notes.append("no LLM extraction step (--skip-judge): rule-based extraction on raw answers, "
                     "not comparable with the paper")
        judged = [it.answer for it in items]

    answers = [extract_answer_from_image(folder, file_path, a) for a in judged]
    for it, a in zip(items, answers):
        it.extracted = a

    if folder == "Before_rating":
        metrics, per_item = llm_score.jiping(JIPING_MODE.get(file_path, "score"), answers)
        _attach(items, per_item)
        return metrics, notes

    metrics, per_item, more = run_evaluator(folder, file_path, [it.gold for it in items], answers,
                                            items, multimodal=True)
    _attach(items, per_item)
    return metrics, notes + more
