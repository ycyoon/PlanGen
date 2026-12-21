"""Declared QA metrics, separately reporting exact, token and substring scores."""

import re
import string
from collections import Counter


def normalize(text):
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def score(answer, aliases):
    prediction = normalize(answer)
    tokens = prediction.split()
    result = {"em": 0.0, "f1": 0.0, "match": 0.0}
    for alias in aliases:
        gold = normalize(alias)
        truth = gold.split()
        common = sum((Counter(tokens) & Counter(truth)).values())
        f1 = 2 * common / (len(tokens) + len(truth)) if tokens and truth else float(tokens == truth)
        result["em"] = max(result["em"], float(prediction == gold))
        result["f1"] = max(result["f1"], f1)
        result["match"] = max(result["match"], float(bool(gold) and gold in prediction))
    return result
