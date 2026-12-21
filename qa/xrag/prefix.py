import json

import numpy as np

from qa.core import RUN, read, save, sha

D = RUN / "xrag"
base = D / "jobs"
checks = {}


def main():
    results = {}

    def check(p):
        h = sha(p)
        assert h == read(p.parent / "COMPLETED.json")["files"][str(p)]
        checks[str(p.relative_to(RUN))] = h
        return p

    old = read(D / "RESULTS.json")["results"]
    rng = np.random.default_rng(2026122040)
    for name, obj in old.items():
        kept = {}
        for shard in range(8):
            p = check(base / f"C3_eval_{name}_{shard}" / "PREDICTIONS.jsonl")
            for row in map(json.loads, p.open()):
                assert row["dataset"] == name and row["batch_size"] == 1
                k = (row["index"], row["condition"])
                assert k not in kept
                kept[k] = row["passage_id"], row["first_k"]["8"], row["score"]
        n = obj["questions"]
        assert len(kept) == 7 * n
        ids = [kept[i, "closed"][0] for i in range(n)]
        groups, inv = np.unique(ids, return_inverse=True)
        m = len(groups)
        assert m == obj["passage_clusters"]
        a = {}
        levels = {}
        metrics = ["match", "f1"]
        for method in obj["absolute"]:
            assert [kept[i, method][0] for i in range(n)] == ids
            a[method] = 100 * np.array([[kept[i, method][1][j] for j in metrics] for i in range(n)])
            levels[method] = dict(zip(metrics, a[method].mean(0).tolist()))
            for j in metrics:
                assert abs(levels[method][j] - obj["first_k_scores"][method]["8"][j]) < 1e-8
                assert (
                    abs(
                        100 * np.mean([kept[i, method][2][j] for i in range(n)])
                        - obj["absolute"][method][j]
                    )
                    < 1e-8
                )
        diff = a["nonsense"] - a["closed"]
        agg = np.stack([np.bincount(inv, weights=x) for x in diff.T] + [np.bincount(inv)], 1)
        rep = []
        for i in range(200):
            ix = rng.integers(0, m, size=(250, m))
            sums = np.stack([a[ix].sum(1) for a in agg.T], 1)
            rep.append(sums[:, :2] / sums[:, 2:])
        ci = np.quantile(np.vstack(rep), [0.025 / 6, 1 - 0.025 / 6], axis=0)
        results[name] = dict(n=n, groups=m, levels=levels, diff=np.vstack([diff.mean(0), ci]).T.tolist())
        print(name, results[name]["diff"], flush=True)

    save(D / "PREFIX.json", dict(results=results, hashes=checks, draws=50000, family=6))


if __name__ == "__main__":
    main()
