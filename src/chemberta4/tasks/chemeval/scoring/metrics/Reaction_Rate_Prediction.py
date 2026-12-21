"""
Original file: https://github.com/USTC-StarTeam/ChemEval/blob/main/Textual/code%20evaluate/Reaction_Rate_Prediction.py

No extractor in 2_Extract.py matches this task, so the official evaluator reads the RAW model
answer. Each side is parsed into a range from its first two numbers ("-" is treated as a
separator, so signs are lost), and the score is intersection / union of the two ranges.
File score = mean over rows (rows without two numbers in the answer score 0).
"""
import re
import statistics


def parse_range(range_str):
    numbers = re.findall(r"[+-]?[0-9]*\.?[0-9]+", range_str.replace("-", " "))
    if len(numbers) < 2:
        return None
    low, high = map(float, numbers[:2])
    return low, high


def calculate_overlap(answer, gold):
    if answer is None:
        return 0
    answer_range = parse_range(str(answer))
    gold_range = parse_range(str(gold))
    if answer_range is None or gold_range is None:
        return 0

    intersection = max(0, min(answer_range[1], gold_range[1]) - max(answer_range[0], gold_range[0]))
    union = max(answer_range[1], gold_range[1]) - min(answer_range[0], gold_range[0])
    if union == 0:
        return 0
    return intersection / union


def reaction_rate(golds, raw_answers):
    per_item = [{"Overlap": calculate_overlap(a, g)} for a, g in zip(raw_answers, golds)]
    val = statistics.mean(x["Overlap"] for x in per_item) if per_item else 0.0
    return {"Overlap": val}, per_item
