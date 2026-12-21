"""Compare gain definitions at the same document count and with the same fallback."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
from numba import njit
from scipy.stats import spearmanr

from qa.core import RUN, read, save, sha

BUDGETS = {"xrag": [920, 1520], "icae": [1620, 1800]}


def ordering(scores, keys):
    tie = np.array([hashlib.sha256(k.encode()).hexdigest() for k in keys])
    return np.stack([np.lexsort((tie, -s)) for s in scores])


def at_cutoff(scores, k):
    margin = np.sort(scores, axis=1)[:, -k, None]
    above = scores > margin
    ties = scores == margin
    return above + ties * ((k - above.sum(1)) / ties.sum(1))[:, None]


def compare(ranks, keys, doc, fallback, k):
    n = len(keys)
    delta = (doc - fallback) * 100
    out = {"random": float(100 * fallback.mean() + k / n * delta.mean())}
    order = {name: ordering(s, keys) for name, s in ranks.items()}
    sets = {name: np.argsort(o, axis=1) < k for name, o in order.items()}
    for name, s in ranks.items():
        assert s.shape == doc.shape and np.isfinite(s).all()
        corr = [float(spearmanr(a, b).statistic) for a, b in zip(s, ranks["unadapted"])]
        v = 100 * fallback.mean(1) + (sets[name] * delta).mean(1)
        out[name] = dict(
            f1=float(v.mean()),
            seeds=v.tolist(),
            rho=float(np.mean(corr)),
            common=float((sets[name] & sets["unadapted"]).sum(1).mean()),
            expected_ties=float((at_cutoff(s, k) * delta).mean() + 100 * fallback.mean()),
        )
    return out


@njit
def reallocate(order, component, delta, sw, cw, counts, k1, k2):
    # Matched minus unadapted. Re-select after resampling components, including copies.
    out = np.zeros((len(sw), 2))
    for b in range(len(sw)):
        n = counts[b]
        lo = (k1 * n) // 4000
        hi = (k2 * n) // 4000
        for j in range(5):
            wt = sw[b, j]
            if wt == 0:
                continue
            for h in range(2):
                i = 0
                left = 0.0
                right = 0.0
                for q in order[h, j]:
                    m = cw[b, component[q]]
                    if m == 0:
                        continue
                    if i < lo:
                        left += delta[j, q] * min(lo - i, m)
                    right += delta[j, q] * min(hi - i, m)
                    i += m
                    if i >= hi:
                        break
                scale = (2 * h - 1) * wt / (5 * n)
                out[b, 0] += scale * left
                out[b, 1] += scale * right
    return out


def intervals(ranks, groups, keys, delta, ks, draws=20000):
    g, idx = np.unique(groups, return_inverse=True)
    sizes = np.bincount(idx)
    order = np.stack([ordering(ranks[name], keys) for name in ("unadapted", "closed")])
    rng = np.random.default_rng(2026122043)
    reps = []
    for start in range(0, draws, 200):
        n = min(200, draws - start)
        sw = rng.multinomial(5, np.full(5, 0.2), n)
        cw = rng.multinomial(len(g), np.full(len(g), 1 / len(g)), n)
        reps.append(reallocate(order, idx, delta, sw, cw, cw @ sizes, *ks))
    return np.vstack(reps)


def run(base):
    f = np.load(base / "inputs/features.npz")
    test = f["roles"] == "confirmation"
    keys = f["keys"][test]
    groups = f["groups"][test]
    assert len(keys) == 4000 and len(set(groups)) == 1846
    results = {}
    for arch, ks in BUDGETS.items():
        folder = base / "predictions" / arch
        assert sha(folder / "scores.npz") == read(folder / "SELECTION.json")["scores"]
        pred = np.load(folder / "scores.npz")
        np.testing.assert_array_equal(keys, pred["keys"])
        data = np.load(base / "inputs" / (arch + ".npz"))
        doc = data["document"][:, test]
        closed = data["closed"][:, test]
        raw = {"unadapted": doc - pred["native_f1"][None, :], "closed": doc - closed}
        learned = {k: pred[k] for k in ("unadapted", "closed", "constant")}
        result = dict(
            native=100 * pred["native_f1"].mean(), closed=100 * closed.mean(), document=100 * doc.mean()
        )
        samples = intervals(learned, groups, keys, (doc - closed) * 100, ks)
        np.savez(base / (arch + "_draws.npz"), draws=samples)
        for j, k in enumerate(ks):
            r = compare(learned, keys, doc, closed, k)
            h = compare(raw, keys, doc, closed, k)
            diff = r["closed"]["f1"] - r["unadapted"]["f1"]
            assert h["closed"]["f1"] >= h["unadapted"]["f1"] - 1e-10
            ci = np.quantile(samples[:, j], [0.025 / 4, 1 - 0.025 / 4])
            result[k] = dict(hindsight=h, learned=r, contrast=[diff, *ci.tolist()])
        results[arch] = result
    save(
        base / "RESULTS.json",
        dict(results=results, draws=20000, family=4, seed=2026122043, script=sha(Path(__file__))),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=RUN / "selection")
    run(p.parse_args().base)
