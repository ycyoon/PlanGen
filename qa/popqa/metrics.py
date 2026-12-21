"""Preconfirmation alias-normalization correction; raw evaluator scores remain."""

from .scoring import normalize, score


def primary_score(answer, aliases):
    usable = [alias for alias in aliases if normalize(alias)]
    assert usable, "At least one nonempty normalized gold answer is required"
    return score(answer, usable)
