"""CPU checks using the bundled paired examples. No model downloads."""

import gzip
import json
from collections import Counter

import numpy as np

from qa.core import ROOT, read
from qa.popqa.bootstrap import interval
from qa.popqa.metrics import primary_score
from qa.selection.compare import at_cutoff, compare, reallocate
from qa.selection.policy import paired
from qa.xrag.native_scores import clean
from qa.xrag.scoring import scores


def main():
    with gzip.open(ROOT / "examples/fictional_bulletins.jsonl.gz", "rt") as stream:
        rows = [json.loads(line) for line in stream]
    pairs = {(r["split"], r["pair"], r["world"]): r for r in rows}
    assert len(pairs) == len(rows) == 2688
    positions = Counter()
    for (split, i, w), a in pairs.items():
        if w:
            continue
        b = pairs[split, i, 1]
        assert a["question"] == b["question"]
        assert a["answer"] == b["alternative"] and a["answer"] != b["answer"]
        left, right = a["context_ids"], b["context_ids"]
        assert len(left) == len(right) == 1024
        assert sum(i != j for i, j in zip(left, right)) == 2 and Counter(left) == Counter(right)
        if split == "confirmation":
            positions[a["prefix_tokens"]] += 1
    assert positions == {i: 64 for i in [0, 256, 512, 768]}
    assert primary_score("The capital is Paris.", ["Paris"])["match"] == 1
    assert scores("Paris, France", ["Paris"])["em"] == 0
    assert scores("Paris, France", ["Paris"])["match"] == 100
    ci = interval(np.ones((2, 3)), ["a", "b", "b"], draws=50)
    assert ci["mean"] == ci["low"] == ci["high"] == 1
    keys = np.array(["a", "b", "c"])
    d = np.array([[0.9, 0.8, 0.5]])
    c = np.array([[0.9, 0, 0.5]])
    result = compare(dict(unadapted=d, closed=d - c), keys, d, c, 1)
    assert result["closed"]["common"] == 0
    np.testing.assert_allclose(result["closed"]["f1"] - result["unadapted"]["f1"], 80 / 3)
    np.testing.assert_allclose(at_cutoff(np.array([[1.0, 1.0, 0.0]]), 1), [[0.5, 0.5, 0.0]])
    order = np.repeat(np.array([[[0, 1, 2]], [[1, 0, 2]]]), 5, axis=1)
    # A duplicate question changes the sample size and the number of selected items.
    reps = reallocate(
        order,
        np.array([0, 1, 1]),
        np.repeat((d - c) * 100, 5, 0),
        np.ones((1, 5)),
        np.array([[2, 1]]),
        np.array([4]),
        1000,
        2000,
    )
    np.testing.assert_allclose(reps, [[20, 20]])
    assert clean(" Paris</s><pad><pad>") == "Paris"
    assert clean("Ber<pad>lin.") == "Berlin."
    assert scores(clean("Tokyo</s>"), ["Tokyo"])["f1"] == 100
    weights = np.array([[2, 1]])
    draws = paired(
        order,
        np.array([0, 1, 1]),
        np.repeat((d - c) * 100, 5, 0),
        np.tile([0.0, 80.0], (5, 1)),
        np.ones((1, 5)),
        weights,
        np.array([4]),
        np.array([1000, 2000]),
    )
    np.testing.assert_allclose(draws[:, 1] - draws[:, 0], reps)
    np.testing.assert_allclose(draws[:, -1], [[5, 10]])
    plan = read(ROOT / "qa/plans.json")
    assert [len(plan[stage]) for stage in ("C3", "F3", "T17")] == [37, 12, 23]
    print("QA_SMOKE_PASS")


if __name__ == "__main__":
    main()
