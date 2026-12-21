import collections
import re
import string
import unicodedata

import regex


def tokens(text):
    return regex.findall(r"[\p{L}\p{N}\p{M}]+|[^\p{Z}\p{C}]", unicodedata.normalize("NFD", text).lower())


def normal(text):
    text = "".join(c for c in text.lower() if c not in string.punctuation)
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def scores(answer, aliases):
    predicted = tokens(answer)
    m = False
    for alias in aliases:
        target = tokens(alias)
        m = m or any(
            predicted[i : i + len(target)] == target for i in range(len(predicted) - len(target) + 1)
        )
    em = max(normal(answer) == normal(a) for a in aliases)
    p = normal(answer).split()
    f = []
    for a in aliases:
        t = normal(a).split()
        overlap = sum((collections.Counter(p) & collections.Counter(t)).values())
        f.append(2 * overlap / (len(p) + len(t)) if overlap else 0.0)
    return dict(match=100 * float(m), em=100 * float(em), f1=100 * max(f))
