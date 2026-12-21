"""Recheck QASPER outputs and analyze annotation overlap, answer length and trained controls."""

import collections
import json
import re
import string
import tarfile
from pathlib import Path

import numpy as np
import sentencepiece as spm

from qa.core import ASSETS, RUN, model_dir, read, save, sha

D = RUN / "retrieval"
Q = D
C = RUN / "qasper"


def words(x):
    return re.sub(
        r"\b(a|an|the)\b", " ", x.lower().translate(str.maketrans("", "", string.punctuation))
    ).split()


def score(pred, truths):
    q = words(pred)
    pc = collections.Counter(q)
    return max(200 * sum((pc & g).values()) / max(1, len(q) + n) for n, g in truths)


def run():
    assert sha(Q / "RESULTS.json") == read(Q / "INDEPENDENT_CHECK.json")["results_sha256"]
    ann = ASSETS / "raw/qasper-test-and-evaluator-v0.3.tgz"
    with tarfile.open(ann) as z:
        papers = json.load(z.extractfile("qasper-test-v0.3.json"))
    norm = lambda s: " ".join(s.split())
    evidence = {}
    for pid, p in papers.items():
        ps = {norm(t) for sec in p["full_text"] for t in sec["paragraphs"]}
        for qa in p["qas"]:
            groups = []
            for obj in qa["answers"]:
                a = obj["answer"]
                ans = (
                    ", ".join(a["extractive_spans"]) if a["extractive_spans"] else a["free_form_answer"]
                )
                ev = set(map(norm, a["evidence"]))
                if not a["unanswerable"] and a.get("yes_no") is None and ans.strip() and ev and ev <= ps:
                    groups.append(ev)
            evidence[qa["question_id"]] = groups
    items = read(C / "data/test.json")
    labs = [[(len(words(a)), collections.Counter(words(a))) for a in y["aliases"]] for y in items]
    ids, inv = np.unique([r["paper_id"] for r in items], return_inverse=True)
    assert len(items) == 979 and len(ids) == 388
    ps = read(Q / "RETRIEVAL_INPUTS.json")["paragraphs"]
    pols = read(Q / "RETRIEVAL.json")["contexts"]
    hits = {}
    des = {}
    for pol, rows in pols.items():
        hm = []
        complete = []
        pr = []
        for i, row in enumerate(rows):
            assert (
                not row["truncated"]
                and items[i]["key"] == row["key"]
                and items[i]["paper_id"] == row["paper_id"]
            )
            chosen = {ps[j]["text"] for j in row["paragraph_indices"]}
            assert all(ps[j]["paper_id"] == row["paper_id"] for j in row["paragraph_indices"])
            gold = evidence[row["key"]]
            assert gold
            relevant = set.union(*gold)
            hm.append(bool(relevant & chosen))
            complete.append(any(g <= chosen for g in gold))
            pr.append(len(chosen & relevant) / len(relevant))
        hits[pol] = np.array(hm)
        des[pol] = dict(hits=sum(hm), full=sum(complete), macro_recall=100 * np.mean(pr))
    tok = spm.SentencePieceProcessor(
        model_file=str(model_dir("Hannibal046/xrag-7b") / "tokenizer.model")
    )

    def decode(ids):
        out = []
        part = []
        for j in ids:
            if j == 32001:
                out.extend([tok.decode(part), "<xRAG>"])
                part = []
            elif 2 < j < 32000:
                part.append(j)
        return " ".join(out + [tok.decode(part)]).strip()

    checks = {}

    def rows(folder, condition):
        f = folder / (condition + ".jsonl")
        rec = read(folder / "COMPLETED.json")
        h = sha(f)
        assert h == rec["raw_sha256"][condition]
        checks[str(f.relative_to(RUN))] = h
        values = []
        for i, line in enumerate(f.open()):
            item = json.loads(line)
            assert item["key"] == items[i]["key"] and item["paper_id"] == items[i]["paper_id"]
            t = item["prediction_ids"]
            p = item["prediction"].strip()
            assert words(p) == words(decode(t)), (p, decode(t), i, f)
            f1 = score(p, labs[i])
            assert abs(f1 - item["f1"]) < 1e-8
            values.append([f1, len(t), score(decode(t[:16]), labs[i]), item["em"]])
        assert len(values) == 979
        return np.array(values)

    raw = {}
    for a in ["closed", "full"]:
        raw[a] = np.repeat(rows(C / "jobs/reference--test", a)[None, :, :], 10, axis=0)
    for a in ["remote", "question", "constant"]:
        raw[a] = np.stack([rows(C / "jobs" / f"confirm--{a}--{s}", "intact") for s in range(501, 511)])
    raw["zero"] = np.stack(
        [rows(C / "jobs" / f"confirm--remote--{s}", "zeroed") for s in range(501, 511)]
    )
    result = read(Q / "RESULTS.json")
    for p in pols:
        raw[p] = np.stack([rows(Q / "jobs" / f"eval--{p}--{s}", "intact") for s in range(501, 511)])
        for a, k in [("constant", "C_constant"), ("question", "U_question")]:
            diff = raw[p][:, :, 0] - raw[a][:, :, 0]
            assert abs(diff.mean() - result["effects"][p + "/" + k]["estimate"]) < 1e-8
            des[p][k] = result["effects"][p + "/" + k]
    summary = {
        a: dict(zip(["F1", "tokens", "prefix16", "EM"], map(float, x.mean((0, 1)))))
        for a, x in raw.items()
    }
    # One simultaneous exploratory family of 13. Paired bootstrap resamples the same
    # papers and training orders for every numerator and denominator.
    rng = np.random.default_rng(2026122038)
    B = 50000
    groups = len(ids)

    def ratios(a, mask):
        total = np.stack([np.bincount(inv, weights=vals * mask, minlength=groups) for vals in a])
        counts = np.bincount(inv, weights=mask, minlength=groups)
        return total, counts

    cells = [
        (
            "constant-question",
            raw["constant"][:, :, 0] - raw["question"][:, :, 0],
            np.ones(len(items), bool),
        )
    ]
    for p in pols:
        diff = raw[p][:, :, 0] - raw["constant"][:, :, 0]
        for name, mask in [("hit", hits[p]), ("miss", ~hits[p])]:
            cells.append((p + "_" + name, diff, mask))
            des[p][name] = {k: raw[k][:, mask, 0].mean() for k in [p, "constant", "question", "closed"]}
    nums, den = map(np.stack, zip(*(ratios(a, m) for k, a, m in cells)))
    chunks = []
    for i in range(B // 1000):
        sw = rng.multinomial(10, np.full(10, 0.1), 1000)
        pw = rng.multinomial(groups, np.full(groups, 1 / groups), 1000)
        vals = (pw @ nums.reshape(-1, groups).T).reshape(1000, len(cells), 10)
        chunks.append((vals * sw[:, None, :]).sum(2) / (10 * (pw @ den.T)))
    r = np.concatenate(chunks)
    estimates = np.array([a[:, m].mean() for k, a, m in cells])
    r = np.c_[r, r[:, 1::2] - r[:, 2::2]]
    estimates = np.r_[estimates, estimates[1::2] - estimates[2::2]]
    labels = [k for k, a, m in cells] + [p + "_contrast" for p in pols]
    assert len(labels) == 13
    ranges = np.quantile(r, [0.025 / 13, 1 - 0.025 / 13], axis=0)
    ci = {name: [estimates[i], *ranges[:, i]] for i, name in enumerate(labels)}
    np.savez_compressed(
        D / "qasper_rows.npz", **raw, **{"hits_" + k: v for k, v in hits.items()}, inv=inv
    )
    out = dict(
        scores=summary,
        policies=des,
        intervals=ci,
        draws=B,
        seed=2026122038,
        answers=len(checks) * 979,
        hashes=checks,
        labels=sha(C / "data/test.json"),
        annotations=sha(ann),
        script=sha(Path(__file__)),
        arrays=sha(D / "qasper_rows.npz"),
    )
    save(D / "QASPER.json", out)
    print(summary, ci)


if __name__ == "__main__":
    run()
