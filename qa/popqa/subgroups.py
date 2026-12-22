"""Alias coverage and paired answer-F1 gains in the actual 1,024-token inputs."""

import csv
import json
import re
from collections import Counter

import numpy as np
from transformers import AutoTokenizer

from qa.core import ASSETS, RUN, lines, read, save, sha
from .metrics import primary_score


def contains(text, aliases):
    passage = " " + " ".join(re.findall(r"\w+", text.casefold())) + " "
    for alias in aliases:
        term = " ".join(re.findall(r"\w+", alias.casefold()))
        if term and " " + term + " " in passage:
            return True
    return False


def estimate(diffs, groups, hits, draws=50000):
    # The seed and connected-component samples are shared by both readers and both strata.
    _, idx = np.unique(groups, return_inverse=True)
    size = int(idx.max()) + 1
    nseeds = diffs.shape[1]
    masks = np.array([hits, ~hits])
    counts = np.array([np.bincount(idx, weights=m, minlength=size) for m in masks])
    sums = np.array(
        [
            np.bincount(idx, weights=x * m, minlength=size)
            for a in diffs
            for m in masks
            for x in a
        ]
    )
    rng = np.random.default_rng(22122247)
    boot = []
    for start in range(0, draws, 250):
        n = min(250, draws - start)
        seed = rng.multinomial(nseeds, np.full(nseeds, 1 / nseeds), n)
        comp = rng.multinomial(size, np.full(size, 1 / size), n)
        den = (comp @ counts.T) * nseeds
        assert (den > 0).all()
        total = (comp @ sums.T).reshape(n, len(diffs), len(masks), nseeds)
        boot.append((total * seed[:, None, None, :]).sum(-1) / den[:, None, :])
    alpha = 0.025 / (len(diffs) * len(masks))
    return np.quantile(np.concatenate(boot), [alpha, 1 - alpha], axis=0)


def summarize(base=RUN / "popqa"):
    split = read(base / "SPLIT.json")
    ids = read(base / "controls/ELIGIBLE_ROLES.json")["roles"]["confirmation"]
    groups = [split["rows"][str(i)]["group"] for i in ids]
    rows = {v["index"]: v for v in read(base / "data/encoder_inputs.json")}
    assert set(rows) == set(map(int, split["rows"])) and len(rows) == 14257
    seeds = read(base / "EXPERIMENT.json")["seeds"]
    tok = AutoTokenizer.from_pretrained(
        ASSETS / "models/mistral-7b-instruct-v0.2",
        local_files_only=True,
        use_fast=False,
    )
    hit = {
        i: contains(
            tok.decode(v["context_ids"], skip_special_tokens=True), v["aliases"]
        )
        for i, v in rows.items()
    }
    prepared = list(hit)
    raw = read(ASSETS / "raw/popqa.json")
    with (ASSETS / "raw/popQA.tsv").open() as file:
        official = list(csv.DictReader(file, delimiter="\t"))
    assert len(raw) == len(official) == 14267
    for i, item in enumerate(official):
        if i in hit:
            assert rows[i]["relation"] == item["prop"]
            continue
        assert item["question"] == raw[i]["question"]
        text = "\n\n".join(raw[i]["passages"][:10])
        tokens = tok(
            text, add_special_tokens=True, max_length=1024, truncation=True
        ).input_ids
        hit[i] = contains(
            tok.decode(tokens, skip_special_tokens=True),
            json.loads(item["possible_answers"]),
        )
        rows[i] = dict(relation=item["prop"])
    eligible = np.mean(list(hit.values()))
    roles = read(base / "controls/ELIGIBLE_ROLES.json")["roles"]
    retained = [i for split_ids in roles.values() for i in split_ids]
    assert len(set(retained)) == len(retained) == 14224
    mask = np.array([hit[i] for i in ids])
    report = dict(groups=len(set(groups)), counts={}, gains={})
    for group, indices in [
        ("all", rows),
        ("prepared", prepared),
        ("retained", retained),
        ("confirmation", ids),
    ]:
        report["counts"][group] = dict(
            total=len(indices),
            hits=sum(hit[i] for i in indices),
            relations=dict(Counter(rows[i]["relation"] for i in indices)),
        )
    diffs = []
    for arch in ("icae", "xrag"):
        arms = []
        for arm in ("document", "closed"):
            data = []
            for s in seeds:
                d = base / "evaluations/confirmation" / f"final_{arch}_{arm}_seed{s}"
                f = d / "PREDICTIONS.jsonl"
                assert sha(f) == read(d / "COMPLETED.json")["predictions_sha256"]
                a = {}
                for r in lines(f):
                    if r["mode"] == "normal":
                        i = r["index"]
                        assert r["key"] == rows[i]["key"] and i not in a
                        a[i] = (
                            100 * primary_score(r["answer"], rows[i]["aliases"])["f1"]
                        )
                assert set(a) == set(ids)
                data.append([a[i] for i in ids])
            arms.append(np.array(data))
        diffs.append(arms[0] - arms[1])
    bounds = estimate(np.stack(diffs), groups, mask)
    for i, arch in enumerate(("icae", "xrag")):
        by_group = [diffs[i][:, m].mean() for m in (mask, ~mask)]
        out = {
            key: [float(by_group[k]), *bounds[:, i, k].tolist()]
            for k, key in enumerate(("hit", "miss"))
        }
        out["mean"] = float(diffs[i].mean())
        out["reweighted"] = float(np.dot([eligible, 1 - eligible], by_group))
        report["gains"][arch] = out
    return report


if __name__ == "__main__":
    save(RUN / "alias_coverage.json", summarize())
