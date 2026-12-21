import numpy as np

from qa.core import RUN, read, save, sha
from qa.popqa.bootstrap import interval
from qa.popqa.scoring import score


def paired(rows):
    found = {}
    for r in rows:
        if r["role"] != "confirmation":
            continue
        k = (r["pair"], r["world"])
        assert k not in found
        found[k] = r
    keys = sorted(set(k[0] for k in found))
    assert len(keys) == 256 and len(found) == 512
    scores = []
    for i in keys:
        a, b = found[i, 0], found[i, 1]
        assert a["gold"] == b["alternative"] and b["gold"] == a["alternative"]
        hit = [score(r["answer"], [r["gold"]])["em"] for r in [a, b]]
        assert hit == [a["score"]["em"], b["score"]["em"]]
        either = [score(r["answer"], [r["gold"], r["alternative"]])["em"] for r in [a, b]]
        scores.append([a["prefix_tokens"], 100 * hit[0], 100 * hit[1], 50 * sum(either)])
    return np.asarray(scores)


def main():
    root = RUN / "popqa/facts"
    result = {}
    for arch in ["icae", "xrag"]:
        for arm in ["document", "closed", "full"]:
            values = []
            for seed in range(112601, 112606):
                folder = root / f"{arch}_{arm}_{seed}"
                file = folder / "PREDICTIONS.json"
                assert sha(file) == read(folder / "COMPLETED.json")["predictions_sha256"]
                values.append(paired(read(file)))
            v = np.stack(values)
            both = v[:, :, 1:3].min(2)
            result[f"{arch}_{arm}"] = dict(
                both=both.mean(),
                either=v[:, :, 3].mean(),
                version_a=v[:, :, 1].mean(),
                version_b=v[:, :, 2].mean(),
                individual=v[:, :, 1:3].mean(),
                by_position={str(n): both[v[:, :, 0] == n].mean() for n in [0, 256, 512, 768]},
                marginal_interval=interval(both, list(range(256))),
            )
    save(root / "RESULTS.json", result)


if __name__ == "__main__":
    main()
