"""Score single-answer outputs after removing decoded special tokens, retaining raw scores for comparison."""

from pathlib import Path

import numpy as np

from qa.core import RUN, lines, read, save, sha

from .scoring import scores

METRICS = ("match", "em", "f1")
MODES = ("closed", "document", "swap1", "swap2", "swap3")


def clean(text):
    # Remove the four control strings defined in the checkpoint's special_tokens_map.
    for marker in ("<pad>", "</s>", "<s>", "<unk>"):
        text = text.replace(marker, "")
    return text.strip()


def aggregate(panel, records, mask):
    n = len(panel)
    assert len(mask) == n
    result = np.full((2, len(MODES), n, 3), np.nan)
    markers = np.zeros((len(MODES), n), int)
    for r in records:
        mode = r.get("condition", "closed")
        if mode not in MODES:
            continue
        i = r["index"]
        j = MODES.index(mode)
        row = panel[i]
        assert (
            row["key"] == r["key"]
            and row["aliases"] == r["aliases"]
            and np.isnan(result[0, j, i, 0])
        )
        if j >= 2:
            donor = row["donors"][j - 2]
            assert r["donor_key"] == panel[donor]["key"]
        text = r["answer"]
        markers[j, i] = "</s>" in text
        stripped = clean(text)
        assert "</s>" not in stripped and "<s>" not in stripped and "<pad>" not in stripped
        for b, answer in enumerate([text, stripped]):
            v = scores(answer, row["aliases"])
            result[b, j, i] = [v[m] for m in METRICS]
            if b == 0:
                assert all(abs(r.get(m, v[m]) - v[m]) < 1e-8 for m in METRICS)
    assert np.isfinite(result).all()
    for i, r in enumerate(mask):
        assert r["key"] == panel[i]["key"] and r["old_donors"] == panel[i]["donors"]
    keep = np.array([r["old_alias_excluded"] for r in mask], bool).T
    assert keep.shape == (3, n)
    stats = dict(
        n=n,
        metrics=METRICS,
        pairs=int(keep.sum()),
        markers=dict(zip(MODES, markers.sum(1).tolist())),
    )
    for label, x in zip(["raw", "clean"], result):
        stats[label] = dict(
            closed=x[0].mean(0).tolist(),
            document=x[1].mean(0).tolist(),
            donor_minus_closed=(x[2:] - x[0])[keep].mean(0).tolist(),
        )
    return stats


if __name__ == "__main__":
    out = RUN / "xrag"
    report = {}
    names = ["triviaqa_original", "triviaqa_short", "nq_open_original", "webqa_original"]
    if (out / "jobs/batch4/COMPLETED.json").exists():
        names.append("batch4")
    for name in names:
        dataset = "triviaqa" if name == "batch4" else name.rsplit("_", 1)[0]
        folder = out / "jobs" / name
        path = folder / "answers.jsonl"
        assert sha(path) == read(folder / "COMPLETED.json")["files"][path.name]
        flag = RUN / "likelihood/data" / (dataset + ".json")
        assert sha(flag) == read(RUN / "likelihood/INPUTS.json")["files"][str(flag)]
        report[name] = aggregate(read(out / "data" / flag.name), lines(path), read(flag))
    save(out / "native_scores.json", dict(source=sha(Path(__file__)), results=report))
