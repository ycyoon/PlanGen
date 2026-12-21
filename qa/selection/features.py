import hashlib
import math
import time

import numpy as np
from transformers import AutoTokenizer

from qa.core import ASSETS, RUN, save, sha
from qa.popqa.prepare_inputs import normal

from .data import panels


def feature(row, tok):
    # Include tokenization in timed deployment features, including closed choices.
    ids = tok(row["context"], add_special_tokens=True, truncation=True, max_length=1024).input_ids
    assert ids == row["context_ids"]
    q = normal(row["question"]).split()
    d = normal(tok.decode(ids, skip_special_tokens=True)).split()

    def hashed(words):
        v = np.zeros(128, dtype=np.float32)
        for word in words + [" ".join(words[j : j + 2]) for j in range(len(words) - 1)]:
            h = int.from_bytes(hashlib.blake2b(word.encode(), digest_size=8).digest(), "little")
            v[h % 128] += 1 if (h // 128) % 2 else -1
        return v / max(np.linalg.norm(v), 1e-12)

    a, b = hashed(q), hashed(d)
    qs, ds = set(q), set(d)
    overlap = len(qs & ds) / max(1, len(qs))
    counts = [d.count(w) / max(1, len(d)) for w in qs]
    meta = [
        math.log1p(len(q)),
        math.log1p(len(d)),
        len(qs) / max(1, len(q)),
        len(ds) / max(1, len(d)),
        overlap,
        max(counts, default=0),
        sum(counts),
        len(q) / max(1, len(d)),
        sum(c.isdigit() for c in row["question"]) / max(1, len(row["question"])),
        len(ids) / 1024,
    ]
    return np.r_[a, b, a * b, meta].astype(np.float32)


def main():
    tok = AutoTokenizer.from_pretrained(
        str(ASSETS / "models/mistral-7b-instruct-v0.2"), use_fast=False, local_files_only=True
    )
    prev, rows = panels(RUN / "popqa", RUN / "allocation")
    out = RUN / "allocation/features"
    out.mkdir(exist_ok=True, parents=True)
    fp = out / "FEATURES.npz"
    matrix = []
    elapsed = []
    for row in prev + rows:
        start = time.perf_counter()
        matrix.append(feature(row, tok))
        elapsed.append(time.perf_counter() - start)
    np.savez(
        fp,
        old=np.stack(matrix[: len(prev)]),
        new=np.stack(matrix[len(prev) :]),
        seconds=np.array(elapsed[len(prev) :]),
    )
    save(
        out / "COMPLETED.json",
        dict(files={str(fp.resolve()): sha(fp)}, old_indices=[r["index"] for r in prev]),
    )


if __name__ == "__main__":
    main()
