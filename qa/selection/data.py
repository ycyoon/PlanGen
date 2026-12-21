"""Align per-question reader scores and features without using a test item for fitting."""

import argparse
from pathlib import Path

import numpy as np

from qa.core import RUN, lines, read, save, sha
from qa.popqa.metrics import primary_score

SEEDS = range(112601, 112606)
ARCHS = ("xrag", "icae")
INPUTS = "data/encoder_inputs.json"


def panels(pop, entity):
    old = {r["index"]: r for r in read(pop / INPUTS)}
    roles = read(pop / "controls/ELIGIBLE_ROLES.json")["roles"]
    prev = [old[i] for role in ("router_train", "router_dev", "confirmation") for i in roles[role]]
    rows = read(entity / INPUTS)
    assert len(prev) == 5179 and len(rows) == 6400 and all(r["index"] == i for i, r in enumerate(rows))
    assert len(set(r["key"] for r in prev + rows)) == 11579
    return prev, rows


def aligned(rows, base, arch, seed, arm, legacy, metric="f1"):
    by_key = {}
    for phase in ("development", "confirmation"):
        if arm == "constant" and not legacy and phase == "confirmation":
            continue
        name = f"final_{arch}_{arm}_seed{seed}" if legacy else f"{arch}_{arm}_{seed}"
        folder = base / "evaluations" / phase / name
        path = folder / "PREDICTIONS.jsonl"
        assert sha(path) == read(folder / "COMPLETED.json")["predictions_sha256"]
        for r in lines(path):
            if r["mode"] != "normal":
                continue
            assert r["key"] not in by_key and r["arm"] == arm
            by_key[r["key"]] = r
    out = []
    for row in rows:
        if not legacy and arm == "constant" and row["role"] == "confirmation":
            out.append(np.nan)
            continue
        rec = by_key.pop(row["key"])
        assert rec["index"] == row["index"]
        out.append(primary_score(rec["answer"], row["aliases"])[metric])
    assert not by_key
    return np.array(out)


def prepare(pop, entity, out):
    prev, rows = panels(pop, entity)
    meta = read(entity / "features/COMPLETED.json")
    fp = entity / "features/FEATURES.npz"
    assert sha(fp) == meta["files"][str(fp.resolve())]
    assert meta["old_indices"] == [r["index"] for r in prev]
    f = np.load(fp)
    features = np.r_[f["old"], f["new"]]
    assert features.shape == (11579, 394) and np.isfinite(features).all()
    out.mkdir(exist_ok=True, parents=True)
    with (out / "questions.jsonl").open("w") as stream:
        import json

        for r in prev + rows:
            stream.write(json.dumps({k: r[k] for k in ("key", "question", "aliases")}) + "\n")
    roles = np.array(["router_train"] * len(prev) + [r["role"] for r in rows])
    groups = np.array([""] * len(prev) + [r["group"] for r in rows])
    assert not set(groups[roles == "confirmation"]) & set(groups[roles != "confirmation"])
    np.savez(
        out / "features.npz",
        features=features,
        roles=roles,
        groups=groups,
        keys=[r["key"] for r in prev + rows],
    )
    for arch in ARCHS:
        targets = {}
        for arm in ("closed", "document", "constant"):
            targets[arm] = np.stack(
                [
                    np.r_[
                        aligned(prev, pop, arch, s, arm, True),
                        aligned(rows, entity, arch, s, arm, False),
                    ]
                    for s in SEEDS
                ]
            )
            print(arch, arm, targets[arm].shape, flush=True)
        np.savez(out / (arch + ".npz"), **targets)
    save(out / "INPUTS.json", {p.name: sha(p) for p in out.iterdir() if p.suffix in (".npz", ".jsonl")})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pop", type=Path, default=RUN / "popqa")
    p.add_argument("--entity", type=Path, default=RUN / "allocation")
    p.add_argument("--out", type=Path, default=RUN / "selection/inputs")
    a = p.parse_args()
    prepare(a.pop, a.entity, a.out)
