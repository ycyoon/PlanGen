"""Compare five training labels with the same realized F1, fallback and passage budget."""

import argparse
from pathlib import Path

import numpy as np
from numba import njit
from scipy.stats import spearmanr

from qa.core import RUN, read, save, sha

from .compare import BUDGETS, compare, ordering

LABELS = ("unadapted", "short", "match", "constant", "closed")
REFERENCES = ("unadapted", "short", "match", "random", "popularity", "constant")
RNG = 2026122043


@njit
def paired(orders, component, gains, group_totals, seed_w, group_w, counts, ks):
    """Reselect every ranked policy on the same resampled questions, including copies."""
    m = len(orders)
    out = np.zeros((len(counts), m + 1, 2))
    for b, n in enumerate(counts):
        k0, k1 = ks[0] * n // 4000, ks[1] * n // 4000
        for j, w in enumerate(seed_w[b]):
            if not w:
                continue
            weight = w / (5 * n)
            for h in range(m):
                first, second = 0.0, 0.0
                i = 0
                for q in orders[h, j]:
                    copies = group_w[b, component[q]]
                    if copies == 0:
                        continue
                    if i < k0:
                        first += gains[j, q] * min(copies, k0 - i)
                    second += gains[j, q] * min(copies, k1 - i)
                    i += copies
                    if i >= k1:
                        break
                out[b, h, 0] += first * weight
                out[b, h, 1] += second * weight
            total = 0.0
            for g, v in enumerate(group_totals[j]):
                total += v * group_w[b, g]
            out[b, m, 0] += weight * total * k0 / n
            out[b, m, 1] += weight * total * k1 / n
    return out


def samples(order, groups, gains, ks):
    names = list(order) + ["random"]
    ids, inv = np.unique(groups, return_inverse=True)
    size = np.bincount(inv)
    group_totals = np.stack([np.bincount(inv, weights=v) for v in gains])
    rankings = np.stack(list(order.values()))
    rng = np.random.default_rng(RNG)
    draws = []
    for _ in range(100):
        sw = rng.multinomial(5, np.full(5, 0.2), 200)
        cw = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), 200)
        draws.append(paired(rankings, inv, gains, group_totals, sw, cw, cw @ size, np.array(ks)))
    r = np.vstack(draws)
    return {k: r[:, names.index("closed")] - r[:, names.index(k)] for k in REFERENCES}


def curves(order, gains, base):
    result = {"random": base + np.arange(4001) * gains.mean() / 4000}
    for name, o in order.items():
        ranked = np.take_along_axis(gains, o, axis=1)
        result[name] = base + np.r_[0, ranked.mean(0).cumsum()] / 4000
    return result


def switch(order, doc, closed, k):
    sets = {m: np.argsort(order[m], axis=1) < k for m in ("closed", "unadapted")}
    r = {}
    for name, mask in sets.items():
        only = mask & ~(sets["closed"] & sets["unadapted"])
        info = dict(n=float(only.sum(1).mean()))
        if only.any():
            info.update(
                document=100 * doc[only].mean(),
                fallback=100 * closed[only].mean(),
                gain=100 * (doc - closed)[only].mean(),
            )
        r[name] = info
    return r


def summarize(base):
    x = np.load(base / "inputs/features.npz")
    test = x["roles"] == "confirmation"
    keys = x["keys"][test]
    groups = x["groups"][test]
    assert len(keys) == 4000 and len(np.unique(groups)) == 1846
    ref = read(base / "references.json")
    assert sha(base / "references.npz") == ref["data"]
    metadata = np.load(base / "references.npz")
    np.testing.assert_array_equal(metadata["keys"], keys)
    # Lowest maximum entity pageviews first. Missing values rank first.
    poporder = np.tile(np.argsort(metadata["views"], kind="stable"), (5, 1))
    report = {}
    for arch, ks in BUDGETS.items():
        data = np.load(base / "inputs" / (arch + ".npz"))
        doc, closed = [data[k][:, test] for k in ("document", "closed")]
        gains = (doc - closed) * 100
        p = base / "single_predictions" / arch
        info = read(p / "SELECTION.json")
        assert sha(p / "scores.npz") == info["scores"] and info["audit"]["reference_sha256"] == sha(
            base / "references.json"
        )
        pred = np.load(p / "scores.npz")
        np.testing.assert_array_equal(pred["keys"], keys)
        raw = dict(
            unadapted=doc - pred["native_f1"],
            short=doc - pred["short_scores"][:, 0],
            match=pred["document_match"] - pred["unadapted_scores"][:, 1],
            closed=doc - closed,
        )
        rankings = {m: pred[m] for m in LABELS}
        orders = {m: ordering(v, keys) for m, v in rankings.items()}
        orders["popularity"] = poporder
        draws = samples(orders, groups, gains, ks)
        np.savez_compressed(p / "paired.npz", **draws)
        c = curves(
            dict(
                **orders,
                oracle=ordering(raw["closed"], keys),
                observed_unadapted=ordering(raw["unadapted"], keys),
            ),
            gains,
            100 * closed.mean(),
        )
        for name, v in c.items():
            np.testing.assert_allclose(
                v[[0, -1]], 100 * np.array([closed.mean(), doc.mean()]), atol=1e-9
            )
            assert np.all(v <= c["oracle"] + 1e-9)
        np.savez_compressed(p / "curves.npz", **c)
        results = dict(
            never=closed.mean() * 100,
            always=doc.mean() * 100,
            positive=(doc > closed).sum(1).tolist(),
            nonnegative=(doc >= closed).sum(1).tolist(),
            rho_gain_doc={
                k: float(np.mean([spearmanr(a, b).statistic for a, b in zip(v, doc)]))
                for k, v in raw.items()
            },
            scores=info["scores"],
            curves=sha(p / "curves.npz"),
            draws=sha(p / "paired.npz"),
        )
        for m in ("unadapted", "short"):
            v = pred[m + "_scores"]
            results[m] = dict(
                f1=100 * v[:, 0].mean(),
                match=100 * v[:, 1].mean(),
                length=v[:, 2].mean(),
                capped=float((v[:, 2] == 64).mean()),
            )
        for j, k in enumerate(ks):
            learned = compare(rankings, keys, doc, closed, k)
            hindsight = compare(raw, keys, doc, closed, k)
            levels = {name: float(v[k]) for name, v in c.items()}
            for name in rankings:
                np.testing.assert_allclose(learned[name]["f1"], levels[name], atol=1e-9)
            np.testing.assert_allclose(levels["oracle"], hindsight["closed"]["f1"], atol=1e-9)
            diff = {}
            for name, v in draws.items():
                alpha = 0.025 / (4 if name == "unadapted" else 20)
                diff[name] = [
                    levels["closed"] - levels[name],
                    *np.quantile(v[:, j], [alpha, 1 - alpha]).tolist(),
                ]
            changed = switch(orders, doc, closed, k)
            if changed["closed"]["n"]:
                np.testing.assert_allclose(
                    changed["closed"]["n"]
                    * (changed["closed"]["gain"] - changed["unadapted"]["gain"])
                    / 4000,
                    diff["unadapted"][0],
                    atol=1e-9,
                )
            results[k] = dict(
                levels=levels,
                learned=learned,
                hindsight=hindsight,
                contrast=diff,
                switch=changed,
                chance=k / 4000,
                overlap=learned["closed"]["common"] / k,
            )
        report[arch] = results
    save(
        base / "POLICY.json",
        dict(
            results=report,
            draws=20000,
            rng=RNG,
            script=sha(Path(__file__)),
            families={"primary": 4, "additional": 20},
        ),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", type=Path, default=RUN / "selection")
    summarize(ap.parse_args().base)
