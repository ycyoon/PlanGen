"""Document Match for both datasets and fixed Wikipedia popularity for the evaluation set."""

import argparse
import hashlib
from pathlib import Path

import numpy as np

from qa.core import RUN, read, save, sha

from .data import ARCHS, SEEDS, aligned, panels


def prepare(pop, entity, base):
    prev, rows = panels(pop, entity)
    x = np.load(base / "inputs/features.npz")
    assert x["keys"].tolist() == [r["key"] for r in prev + rows]
    test = x["roles"] == "confirmation"
    source = Path(__file__).with_name("pageviews.json")
    info = read(source)
    keys = x["keys"][test]
    assert hashlib.sha256("\n".join(keys).encode()).hexdigest() == info["order"]
    views = info["october_2022"]
    assert len(views) == 4000 and views.count(None) == 690
    data = dict(views=[-1 if a is None else a for a in views], keys=keys)
    for a in ARCHS:
        for metric in ("f1", "match"):
            values = np.stack(
                [
                    np.r_[
                        aligned(prev, pop, a, s, "document", True, metric),
                        aligned(rows, entity, a, s, "document", False, metric),
                    ]
                    for s in SEEDS
                ]
            )
            if metric == "f1":
                np.testing.assert_array_equal(
                    values, np.load(base / "inputs" / (a + ".npz"))["document"]
                )
            else:
                data[a] = values
    path = base / "references.npz"
    np.savez_compressed(path, **data)
    save(
        base / "references.json",
        dict(source=sha(source), data=sha(path), inputs=sha(base / "inputs/INPUTS.json")),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pop", type=Path, default=RUN / "popqa")
    ap.add_argument("--entity", type=Path, default=RUN / "allocation")
    ap.add_argument("--base", type=Path, default=RUN / "selection")
    args = ap.parse_args()
    prepare(args.pop, args.entity, args.base)
