"""Rescore the saved predictions with nonempty normalized aliases."""

import numpy as np

from qa.core import RUN, lines, read, save, sha

from .bootstrap import interval
from .metrics import primary_score

OUT = RUN / "popqa"


def collect(arch, base=OUT):
    split = read(base / "SPLIT.json")
    ids = read(base / "controls/ELIGIBLE_ROLES.json")["roles"]["confirmation"]
    groups = [split["rows"][str(i)]["group"] for i in ids]
    aliases = {r["index"]: r["aliases"] for r in read(base / "data/encoder_inputs.json")}
    spec = read(base / "EXPERIMENT.json")
    scores = {}
    for name, arm in spec["families"]:
        if name != arch:
            continue
        for seed in spec["seeds"]:
            dest = base / "evaluations/confirmation" / f"final_{arch}_{arm}_seed{seed}"
            path = dest / "PREDICTIONS.jsonl"
            assert sha(path) == read(dest / "COMPLETED.json")["predictions_sha256"]
            conditions = {}
            for r in lines(path):
                i = r["index"]
                assert r["role"] == "confirmation" and r["arm"] == arm and r["architecture"] == arch
                group = conditions.setdefault(r["mode"], {})
                assert i not in group
                s = primary_score(r["answer"], aliases[i])
                group[i] = [
                    100 * s["f1"],
                    100 * s["em"],
                    100 * s["match"],
                    r["canonical_nll_without_eos"],
                    len(r["tokens"]),
                ]
            for mode, rows in conditions.items():
                assert set(rows) == set(ids)
                scores.setdefault(arm + "/" + mode, []).append([rows[i] for i in ids])
    arrays = {k: np.asarray(v) for k, v in scores.items()}
    assert all(a.shape == (len(spec["seeds"]), len(ids), 5) for a in arrays.values())
    return arrays, groups


def summarize(arch, base=OUT, draws=20000):
    arrays, groups = collect(arch, base)
    labels = ["f1", "em", "match", "nll", "length"]
    means = {k: dict(zip(labels, a.mean((0, 1)).tolist())) for k, a in arrays.items()}
    matched = {}
    for arm in ("closed", "constant", "question", "wrong"):
        delta = arrays["document/normal"] - arrays[arm + "/normal"]
        matched[arm] = {
            key: interval(sign * delta[:, :, j], groups, comparisons=8, draws=draws)
            for j, key, sign in [(0, "f1", 1), (3, "nll", -1)]
        }
    return dict(absolute=means, document_gains=matched)


if __name__ == "__main__":
    for arch in ("xrag", "icae"):
        save(OUT / f"{arch}_summary.json", summarize(arch))
