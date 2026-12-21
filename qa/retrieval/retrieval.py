"""Fixed question-only retrieval, never conditioned on reference answers."""

import hashlib
import sys

import numpy as np

from qa.core import now, read, save, sha

from .common import OUT, POLICIES, SHARDS, verify

QUERY_PREFIX = (
    "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: "
)


def stable_rank(scores):
    a = np.asarray(scores, dtype=np.float64)
    assert np.isfinite(a).all()
    return np.lexsort((np.arange(len(a)), -a)).tolist()


def lexical(inputs):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    rankings = {}
    for pid, ids in inputs["paper_indices"].items():
        vec = TfidfVectorizer(
            decode_error="replace", strip_accents="unicode", analyzer="word", stop_words="english"
        )
        index = vec.fit_transform([inputs["paragraphs"][i]["text"] for i in ids])
        for q in inputs["questions"]:
            if q["paper_id"] != pid:
                continue
            scores = cosine_similarity(index, vec.transform([q["question"]])).ravel()
            rankings[q["key"]] = dict(
                indices=[ids[i] for i in stable_rank(scores)],
                scores=[float(scores[i]) for i in stable_rank(scores)],
            )
    return rankings


def load_retrieval_vectors():
    from safetensors.numpy import load_file

    data = read(OUT / "RETRIEVAL_INPUTS.json")
    result = {k: np.zeros((len(data[k]), 4096), dtype=np.float32) for k in ("paragraphs", "questions")}
    seen = {k: set() for k in result}
    receipts = {}
    for s in range(SHARDS):
        d = OUT / "jobs" / f"retrieval--{s}"
        receipt = read(d / "COMPLETED.json")
        assert receipt["cache_sha256"] == sha(d / "encoder.safetensors")
        assert receipt["index_sha256"] == sha(d / "INDEX.json")
        assert receipt["source_sha256"] == sha(OUT / "SOURCE_MANIFEST.json")
        receipts[str(s)] = sha(d / "COMPLETED.json")
        values = load_file(str(d / "encoder.safetensors"))
        idx = read(d / "INDEX.json")
        for k in result:
            for n, meta in enumerate(idx[k]):
                i = meta["index"]
                assert i not in seen[k] and i % SHARDS == s
                assert meta["paper_id"] == data[k][i]["paper_id"]
                result[k][i] = values[k][n]
                seen[k].add(i)
    for k, a in result.items():
        assert seen[k] == set(range(len(a))) and np.isfinite(a).all()
        a /= np.linalg.norm(a.astype(np.float64), axis=1, keepdims=True).astype(np.float32)
    return result, receipts


def assemble(inputs, rankings, tok):
    out = {}
    for policy in POLICIES:
        method, kn = policy.split("_k")
        k = int(kn)
        rows = []
        for q in inputs["questions"]:
            idx = rankings[method][q["key"]]["indices"][:k]
            assert all(inputs["paragraphs"][i]["paper_id"] == q["paper_id"] for i in idx)
            text = "\n\n".join(inputs["paragraphs"][i]["text"] for i in idx)
            full = tok(text, add_special_tokens=True).input_ids
            ids = full[:2048]
            rows.append(
                dict(
                    **q,
                    paragraph_indices=idx,
                    text=text,
                    text_sha256=hashlib.sha256(text.encode()).hexdigest(),
                    input_ids=ids,
                    untruncated_tokens=len(full),
                    truncated=len(full) > 2048,
                    visible_ids_sha256=hashlib.sha256(
                        np.asarray(ids, dtype=np.int64).tobytes()
                    ).hexdigest(),
                )
            )
        out[policy] = rows
    return out


def build():
    from transformers import AutoTokenizer

    from qa.core import model_dir

    inputs = read(OUT / "RETRIEVAL_INPUTS.json")
    lexical_record = read(OUT / "LEXICAL_RANKING.json")
    values, receipts = load_retrieval_vectors()
    dense = {}
    for q in inputs["questions"]:
        ids = inputs["paper_indices"][q["paper_id"]]
        scores = values["paragraphs"][ids].astype(np.float64) @ values["questions"][q["index"]].astype(
            np.float64
        )
        order = stable_rank(scores)
        dense[q["key"]] = dict(indices=[ids[i] for i in order], scores=[float(scores[i]) for i in order])
    tok = AutoTokenizer.from_pretrained(
        str(model_dir("Salesforce/SFR-Embedding-Mistral")), local_files_only=True
    )
    rankings = dict(tfidf=lexical_record["rankings"], sfr=dense)
    contexts = assemble(inputs, rankings, tok)
    return dict(
        time=now(),
        source_sha256=verify(),
        inputs_sha256=sha(OUT / "INPUTS.json"),
        lexical_sha256=sha(OUT / "LEXICAL_RANKING.json"),
        retrieval_receipts=receipts,
        rankings=rankings,
        contexts=contexts,
        gold_labels_used_for_selection=False,
    )


if __name__ == "__main__":
    if "--lexical" in sys.argv:
        import sklearn

        data = read(OUT / "RETRIEVAL_INPUTS.json")
        save(
            OUT / "LEXICAL_RANKING.json",
            dict(
                time=now(),
                sklearn=sklearn.__version__,
                retrieval_inputs_sha256=sha(OUT / "RETRIEVAL_INPUTS.json"),
                rankings=lexical(data),
            ),
        )
    else:
        assert not (OUT / "RETRIEVAL.json").exists()
        save(OUT / "RETRIEVAL.json", build())
