"""Evaluate within-paper evidence coverage only. Cross-check the original TF-IDF orders."""

import json
import math
import tarfile
from collections import Counter, defaultdict

import numpy as np
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer

from qa.core import ASSETS, RUN, read, sha

d = o = q = RUN / "retrieval"


def main():
    inp = q / "RETRIEVAL_INPUTS.json"
    ret = q / "RETRIEVAL.json"
    x = read(inp)
    existing = read(ret)["contexts"]
    qs = x["questions"]
    ids = defaultdict(list)
    for i, w in enumerate(qs):
        ids[w["paper_id"]].append(i)
    assert len(ids) == 388 and len(qs) == 979
    ranks = [None] * len(qs)
    k1 = 1.2
    b = 0.75
    for pid, indices in x["paper_indices"].items():
        tf = TfidfVectorizer(
            decode_error="replace", strip_accents="unicode", analyzer="word", stop_words="english"
        )
        tokenize = tf.build_analyzer()
        docs = [x["paragraphs"][j]["text"] for j in indices]
        mat = tf.fit_transform(docs)
        hits = (tf.transform([qs[i]["question"] for i in ids[pid]]) @ mat.T).toarray()
        counts = [Counter(tokenize(t)) for t in docs]
        n = len(counts)
        df = Counter(w for c in counts for w in c)
        dl = [sum(c.values()) for c in counts]
        avg = sum(dl) / n
        norms = [k1 * (1 - b + b * v / avg) for v in dl]
        for j, i in enumerate(ids[pid]):
            orig = existing["tfidf_k3"][i]["paragraph_indices"]
            # Cosine scores can tie at machine precision after sparse normalization.
            assert np.allclose(
                [hits[j, indices.index(t)] for t in orig], np.sort(hits[j])[::-1][:3], atol=1e-12
            )
            query = Counter(tokenize(qs[i]["question"]))
            wts = {
                w: v * math.log1p((n - df[w] + 0.5) / (df[w] + 0.5)) for w, v in query.items() if df[w]
            }
            scores = [
                sum(v * (k1 + 1) * c[w] / (c[w] + norm) for w, v in wts.items())
                for c, norm in zip(counts, norms)
            ]
            ranks[i] = [indices[t] for t in sorted(range(n), key=lambda t: -scores[t])[:3]]
    assert all(ranks)
    (d / "bm25_top3.json").write_text(json.dumps(ranks) + "\n")
    arch = ASSETS / "raw/qasper-test-and-evaluator-v0.3.tgz"
    prev = read(o / "QASPER.json")
    assert sha(arch) == prev["annotations"]
    with tarfile.open(arch) as tf:
        papers = json.load(tf.extractfile("qasper-test-v0.3.json"))
    ev = {}
    norm = lambda t: " ".join(t.split())
    for pid in ids:
        doc = papers[pid]
        alltext = {norm(t) for s in doc["full_text"] for t in s["paragraphs"]}
        for row in doc["qas"]:
            sets = []
            for a in row["answers"]:
                a = a["answer"]
                e = {norm(z) for z in a["evidence"]}
                text = (
                    ", ".join(a["extractive_spans"]) if a["extractive_spans"] else a["free_form_answer"]
                )
                if (
                    not a["unanswerable"]
                    and a.get("yes_no") is None
                    and text.strip()
                    and e
                    and e <= alltext
                ):
                    sets.append(e)
            ev[row["question_id"]] = sets
    summary = {}
    for k in (1, 3):
        for policy in ["tfidf", "sfr", "bm25"]:
            key = policy + "_k" + str(k)
            vals = []
            for i, query in enumerate(qs):
                ix = ranks[i][:k] if policy == "bm25" else existing[key][i]["paragraph_indices"]
                assert all(x["paragraphs"][z]["paper_id"] == query["paper_id"] for z in ix)
                got = {x["paragraphs"][z]["text"] for z in ix}
                gold = ev[query["key"]]
                u = set.union(*gold)
                a = got & u
                vals.append((bool(a), any(t <= got for t in gold), len(a) / len(u)))
            h, full, mr = zip(*vals)
            z = dict(hits=sum(h), full=sum(full), macro_recall=100 * sum(mr) / 979)
            summary[key] = z
            if policy != "bm25":
                assert all(abs(prev["policies"][key][t] - v) < 1e-8 for t, v in z.items())
            print(key, z)
    meta = dict(
        results=summary,
        sklearn=sklearn.__version__,
        reader_generation=False,
        inputs={str(f): sha(f) for f in (arch, inp, ret, o / "QASPER.json")},
        ranking_sha256=sha(d / "bm25_top3.json"),
    )
    (d / "BM25.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    main()
