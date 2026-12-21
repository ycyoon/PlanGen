"""Paired Match contrasts from the fixed 512-question stopping panels."""

import argparse
from pathlib import Path

import numpy as np

from qa.core import RUN, read, save, sha


def components(rows):
    """Join questions sharing a retrieval ID or a joint generation batch."""
    parent = list(range(len(rows)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first = {}
    for i, row in enumerate(rows):
        for j in (i - i % 4, first.setdefault(row["passage_id"], i)):
            parent[find(i)] = find(j)
    return np.unique([find(i) for i in range(len(rows))], return_inverse=True)[1]


def resample(values, groups, seed, draws=50000):
    counts = np.bincount(groups)
    sums = np.zeros((len(counts), values.shape[1]))
    np.add.at(sums, groups, values)
    rng = np.random.default_rng(seed)
    out = np.empty((draws, values.shape[1]))
    for i in range(0, draws, 256):
        ids = rng.integers(len(counts), size=(min(256, draws - i), len(counts)))
        out[i : i + len(ids)] = sums[ids].sum(1) / counts[ids].sum(1)[:, None]
    return out


def run(base, output):
    receipt = read(base / "READOUT.json")
    assert sha(base / "readout.npz") == receipt["matrix"]
    scores = np.load(base / "readout.npz")
    assert receipt["fields"][0] == "match" and len(scores.files) == 90
    results = {}
    for n, dataset in enumerate(("triviaqa", "nq_open", "webqa")):
        path = base / "inputs" / (dataset + ".json")
        assert sha(path) == receipt["inputs"][path.name]
        rows = read(path)
        assert len(rows) == len({x["key"] for x in rows}) == 512
        groups = components(rows)
        values = {}
        for instruction in ("original", "short"):
            for mode in ("document", "nonsense"):
                key = f"{instruction}_{mode}_"
                for stop in ("punctuation", "batch4", "eos"):
                    suffix = f"_{instruction}_{stop}"
                    a = scores[dataset + "_" + mode + suffix][:, 0]
                    b = scores[dataset + "_closed" + suffix][:, 0]
                    assert a.shape == b.shape == (512,)
                    assert np.isin([a, b], [0, 100]).all()
                    values[key + stop] = a - b
                values[key + "attenuation"] = values[key + "punctuation"] - values[key + "eos"]
        seed = 20261221 + n
        boot = resample(np.column_stack(list(values.values())), groups, seed)
        table = {}
        for j, (key, v) in enumerate(values.items()):
            family = 12 if key.endswith("attenuation") else 36
            q = 0.025 / family
            table[key] = {
                "mean": float(v.mean()),
                "family": family,
                "adjusted": np.quantile(boot[:, j], [q, 1 - q]).tolist(),
                "ordinary95": np.quantile(boot[:, j], [0.025, 0.975]).tolist(),
            }
        results[dataset] = {
            "questions": len(rows),
            "seed": seed,
            "draws": len(boot),
            "components": len(set(groups)),
            "largest": int(np.bincount(groups).max()),
            "effects": table,
        }
    save(output, {"source": sha(base / "READOUT.json"), "datasets": results})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=RUN / "stopping")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    run(args.base, args.output or args.base / "MATCH_INTERVALS.json")
