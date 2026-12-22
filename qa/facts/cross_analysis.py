"""Recompute the top-passage and two-person contrasts with paired bootstrap intervals."""

import numpy as np
from qa.core import RUN, sha, read, save, lines
from qa.popqa.metrics import primary_score

W = RUN / "cross"
J = RUN / "popqa"
src = read(W / "inputs/sha.json")
for f, h in src.items():
    assert sha(W / "inputs" / f) == h
bul = read(W / "inputs/bulletin.json")
pop = read(W / "inputs/pop.json")
assert len(bul) == 512 and len(pop) == 3560 and len({x["key"] for x in pop}) == 3560
for a, b in zip(bul[::2], bul[1::2]):
    assert a["pair"] == b["pair"] and [a["world"], b["world"]] == [0, 1]
    assert a["questions"] == b["questions"] and len(set(a["questions"])) == 2
    assert a["colors"] == b["colors"][::-1] and len(set(a["colors"])) == 2
    assert all(
        sum(m != n for m, n in zip(a[k], b[k], strict=True)) == 2
        for k in ["short", "long"]
    )
assert len({a["pair"] for a in bul}) == 256
seeds = range(112601, 112606)

facts = {}
pop_answers = {}
original = {}
out = dict(facts=facts)


def get(mode, arch, arm, seed):
    tag = f"final_{arch}_{arm}_seed{seed}" if arm != "bulletin" else "icae_bulletin"
    path = W / "results" / (mode + "_" + tag)
    r = read(path / "COMPLETED.json")
    assert r["inputs"] == src and sha(path / "rows.json") == r["sha"]
    x = read(path / "rows.json")
    n = 1 if mode == "pop" else 2
    assert r["n"] == len(x) == (3560 if n == 1 else 1024)
    assert all((j["index"], j["person"]) == divmod(i, n) for i, j in enumerate(x))
    return x


def stats(vals):
    p, lo, hi = list(map(float, [vals[0], *np.quantile(vals[1:], [0.025, 0.975])]))
    return [p, lo, hi]


def interval(v):
    # deterministic paired bootstrap. v = rows, seeds, units
    rng = np.random.default_rng(2026122245)
    k, s, n = v.shape
    a = [v.mean((1, 2))[:, None]]
    for i in range(40):
        ix = rng.integers(0, n, (500, n))
        w = rng.integers(0, s, (500, s))
        a.append(v[:, w[:, :, None], ix[:, None, :]].mean((2, 3)))
    return [stats(100 * x) for x in np.concatenate(a, axis=1)]


for mode, arch, arm in [
    ("long", a, b) for a in ("icae", "xrag") for b in ("full", "document")
] + [
    ("long", "icae", "bulletin"),
    ("short", "xrag", "full"),
    ("short", "xrag", "document"),
]:
    key = "_".join([mode, arch, arm])
    num = [112601] if arm == "bulletin" else seeds
    xs = [get(mode, arch, arm, s) for s in num]
    em = np.array(
        [
            [
                primary_score(z["answer"], [bul[z["index"]]["colors"][z["person"]]])[
                    "em"
                ]
                for z in x
            ]
            for x in xs
        ],
        bool,
    ).reshape(len(xs), 256, 2, 2)
    margin = np.array([[z["margin"] for z in x] for x in xs]).reshape(em.shape)
    v = np.stack(
        [
            em[:, :, :, 0].all(2),
            em[:, :, :, 1].all(2),
            em.all((2, 3)),
            (margin > 0).all((2, 3)),
        ]
    )
    labels = ["first", "second", "four", "preference"]
    iv = interval(v)
    facts[key] = dict(
        n=len(xs) * 256,
        counts=dict(zip(labels, v.sum(2).tolist())),
        **dict(zip(labels, iv)),
    )
    same = (
        np.array(
            [
                [x[i]["tokens"] == x[i + 1]["tokens"] for i in range(0, len(x), 2)]
                for x in xs
            ]
        )
        .reshape(len(xs), 256, 2)
        .all(2)
    )
    one = v[0] ^ v[1]
    facts[key].update(
        one_person=int(one.sum()),
        same_for_both_names=int(same.sum()),
        same_when_one_correct=int((one & same).sum()),
    )
    print(
        key,
        " ".join(
            f"{k} {sum(t)}/{len(xs) * 256}" for k, t in facts[key]["counts"].items()
        ),
        flush=True,
    )
for arm in ("full", "document"):
    xs = [get("pop", "xrag", arm, s) for s in seeds]
    pop_answers[arm] = np.array(
        [
            [
                100 * primary_score(z["answer"], r["aliases"])["f1"]
                for z, r in zip(x, pop)
            ]
            for x in xs
        ]
    )
if len(pop_answers) == 2:
    ids = read(J / "controls/ELIGIBLE_ROLES.json")["roles"]["confirmation"]
    split = read(J / "SPLIT.json")["rows"]
    assert len(ids) == 3560 and all(
        split[str(i)]["split"] == "confirmation" for i in ids
    )
    _, g = np.unique([split[str(i)]["group"] for i in ids], return_inverse=True)
    n = max(g) + 1
    assert n == 2505
    for arm in ("closed", "full", "document"):
        values = []
        for seed in seeds:
            p = (
                J
                / f"evaluations/confirmation/final_xrag_{arm}_seed{seed}/PREDICTIONS.jsonl"
            )
            rows = {z["index"]: z for z in lines(p) if z["mode"] == "normal"}
            assert len(rows) == len(ids) and all(
                rows[i]["key"] == r["key"] for i, r in zip(ids, pop)
            )
            values.append(
                [
                    100 * primary_score(rows[i]["answer"], r["aliases"])["f1"]
                    for i, r in zip(ids, pop)
                ]
            )
        original[arm] = np.array(values)
    arr = np.stack(
        [
            original["closed"],
            pop_answers["document"],
            pop_answers["full"],
            original["document"],
            original["full"],
        ]
    )
    totals = np.array([[np.bincount(g, weights=line) for line in y] for y in arr])
    rng = np.random.default_rng(2026122245)
    w = np.bincount(g)
    draws = [arr.mean((1, 2))[:, None]]
    for _ in range(80):
        ix = rng.integers(n, size=(250, n))
        ww = np.stack([np.bincount(x, minlength=n) for x in ix]).astype(float)
        sw = np.stack(
            [np.bincount(x, minlength=5) for x in rng.integers(5, size=(250, 5))]
        )
        draws.append(((totals @ ww.T) * sw.T).sum(1) / 5 / (ww @ w))
    c, d, f, h, i = np.concatenate(draws, axis=1)
    assert min(f - c) > 0 and min(i - c) > 0
    metrics = dict(
        closed=c,
        doc=d,
        full=f,
        gain=d - c,
        full_gain=f - c,
        retained=100 * (d - c) / (f - c),
        old_doc=h,
        old_full=i,
        old_retained=100 * (h - c) / (i - c),
        diff_doc=d - h,
        diff_full=f - i,
    )
    out["pop"] = dict(
        groups=int(n),
        per_seed=arr.mean(2).tolist(),
        **{k: stats(t) for k, t in metrics.items()},
    )
    print({k: np.round(out["pop"][k], 3).tolist() for k in metrics})
save(W / "summary.json", out)
