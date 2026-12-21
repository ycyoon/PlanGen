"""Inspect the questions selected by only one predictor and recorded encoder times."""

import numpy as np

from qa.core import RUN, lines, read, save, sha

from .compare import BUDGETS, ordering


def main():
    root = RUN / "selection"
    features = np.load(root / "inputs/features.npz")
    sel = features["roles"] == "confirmation"
    results = {}
    for arch, budgets in BUDGETS.items():
        data = np.load(root / "inputs" / f"{arch}.npz")
        doc = data["document"][:, sel]
        fallback = data["closed"][:, sel]
        pred = np.load(root / "predictions" / arch / "scores.npz")
        keys = features["keys"][sel]
        np.testing.assert_array_equal(keys, pred["keys"])
        records = read(RUN / "allocation/data/encoder_inputs.json")
        elapsed = {}
        for shard in range(4):
            folder = RUN / "allocation/cache" / f"{arch}_{shard}"
            index = folder / "INDEX.json"
            assert sha(index) == read(folder / "COMPLETED.json")["index_sha256"]
            for chunk in read(index):
                for row in chunk["items"]:
                    elapsed[records[row["index"]]["key"]] = row["document_encoding_seconds"]
        durations = np.array([elapsed[k] for k in keys])
        row = {"encoder_median_ms": float(1000 * np.median(durations))}
        test = set(keys)
        for name, paths, n in [
            ("unadapted", (root / "jobs").glob(f"{arch}_*/answers.jsonl"), len(keys)),
            (
                "closed",
                (RUN / "allocation/evaluations/confirmation").glob(f"{arch}_closed_*/PREDICTIONS.jsonl"),
                5 * len(keys),
            ),
        ]:
            lengths = [len(r["tokens"]) for path in paths for r in lines(path) if r["key"] in test]
            assert len(lengths) == n
            row[name + "_tokens"] = float(np.mean(lengths))
            row[name + "_at_cap"] = float(np.mean(np.array(lengths) == 64))
        for k in budgets:
            masks = {m: np.argsort(ordering(pred[m], keys), axis=1) < k for m in ["unadapted", "closed"]}
            row[k] = {}
            for m, other in [("unadapted", "closed"), ("closed", "unadapted")]:
                changed = masks[m] & ~masks[other]
                item = dict(mean_count=float(changed.sum(axis=1).mean()))
                if changed.any():
                    item.update(
                        document=float(100 * doc[changed].mean()),
                        fallback=float(100 * fallback[changed].mean()),
                        gain=float(100 * (doc - fallback)[changed].mean()),
                    )
                row[k][m] = item
        results[arch] = row
    save(root / "details.json", results)


if __name__ == "__main__":
    main()
