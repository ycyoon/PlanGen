"""Compute the paired QASPER contrasts and allocations for each selection criterion."""

import argparse
from qa.core import RUN, lines, read, save, sha
from .common import SEEDS, OUT as B
from .matched import ROOT, POL, jobs
from .experiment import metrics
import hashlib
import numpy as np
from qa.qasper.aggregate import bootstrap as evidence
from qa.retrieval.aggregate import bootstrap as retrieval
from qa.selection.retrospective import half


def percent(cells, group, family, rngseed):
    # Resample paper IDs, not individual questions. The same draws apply to all contrasts.
    n = group.max() + 1
    rng = np.random.default_rng(rngseed)
    nums = []
    dens = []
    est = []
    for a, mask in cells.values():
        nums.append([np.bincount(group, weights=x * mask, minlength=n) for x in a])
        dens.append(np.bincount(group, weights=mask, minlength=n))
        est.append(a[:, mask].mean())
    sums = np.array(nums).reshape(-1, n)
    out = []
    for k in range(50):
        sw = rng.multinomial(10, np.full(10, 0.1), 1000)
        pw = rng.multinomial(n, np.full(n, 1 / n), 1000)
        num = (pw @ sums.T).reshape(1000, len(cells), 10)
        out.append((num * sw[:, None, :]).sum(2) / (10 * (pw @ np.asarray(dens).T)))
    b = np.concatenate(out)
    names = list(cells)
    if family == 13:
        b = np.c_[b, b[:, 1::2] - b[:, 2::2]]
        est = np.r_[est, np.subtract(est[1::2], est[2::2])]
        names.extend(k + "_contrast" for k in POL)
    assert family == len(names)
    bounds = np.quantile(b, [0.025 / family, 1 - 0.025 / family], axis=0)
    return {
        name: list(map(float, x)) for name, x in zip(names, np.vstack([est, bounds]).T)
    }


def simultaneous(pairs, selected, groups, method, nll=None):
    a = np.stack([selected[x] - selected[y] for x, y in pairs], axis=-1)
    names = [f"{x}-{y}" for x, y in pairs]
    if method == evidence:
        cols = np.stack([nll[y] - nll[x] for x, y in pairs], axis=-1)
        a = np.concatenate([a, cols], axis=2)
        names += ["NLL_" + k for k in names]
    assert (
        a.shape == (10, 979, 12 if method == evidence else 28) and np.isfinite(a).all()
    )
    point, ci, q = method(a, groups)
    check, other, q2 = method(a, groups, check=True)
    assert np.allclose(point, check, atol=1e-9) and abs(q - q2) < 1e-7
    assert np.max(abs(other - ci)) < 1e-7
    return {k: [float(v), *map(float, r)] for k, v, r in zip(names, point, ci)}, float(
        q
    )


def allocation(a, b, c):
    # Match public script's computation in proportions, including ties by source index.
    result = half(a / 100, b / 100, c / 100)
    tiebreak = [hashlib.sha256(str(i).encode()).hexdigest() for i in range(979)]
    values = []
    for x, y, z in zip(a / 100, b / 100, c / 100):
        sel = []
        for alt in y, z:
            ix = sorted(range(979), key=lambda j: (alt[j] - x[j], tiebreak[j]))[:489]
            alloc = z.copy()
            alloc[ix] = x[ix]
            sel.append(100 * alloc.mean())
        values.append(sel)
    assert result["k"] == 489
    assert (
        np.max(abs(np.mean(values, axis=0) - [result["original"], result["matched"]]))
        < 1e-9
    )
    assert np.all(np.subtract(*np.transpose(values)[::-1]) >= -1e-10)
    return dict(**result, per_seed=values)


def load_rows(selection):
    test = read(B / "data/test.json")
    rows = RUN / "retrieval/qasper_rows.npz"
    assert sha(rows) == read(rows.with_name("QASPER.json"))["arrays"]
    old = np.load(rows)
    data = {k: old[k] for k in old.files if k == "inv" or k.startswith("hits_")}
    # Use the singleton reference scores for all conditions, including the zero vector.
    for key, folder, cond in [
        ("closed", "reference--test", "closed"),
        ("full", "reference--test", "full"),
        ("zero", "confirm--remote--501", "zeroed"),
    ]:
        d = B / "jobs" / folder
        file = d / (cond + ".jsonl")
        assert sha(file) == read(d / "COMPLETED.json")["raw_sha256"][cond]
        refs = list(lines(file))
        assert [r["key"] for r in refs] == [r["key"] for r in test]
        base = old[key][0]
        np.testing.assert_allclose(base[:, 0], [r["f1"] for r in refs])
        assert base.shape == (979, 4)
        matrix = np.column_stack([base, [r["nll"] for r in refs], base[:, 1] == 96])
        data[key] = np.repeat(matrix[None], 10, axis=0)
    short = list(lines(B / "short/answers.jsonl"))
    assert [r["key"] for r in short] == [r["key"] for r in test]
    mat = np.array(
        [
            [r["f1"], len(r["ids"]), r["f16"], r["em"], np.nan, len(r["ids"]) == 96]
            for r in short
        ]
    )
    data["closed_short"] = np.repeat(mat[None], 10, axis=0)
    choice = read(ROOT / "SELECTED.json")
    seen = {}
    prompts = {}
    for label, seed, arm in jobs():
        series = choice[arm]["series"] if seed and selection == "f1" else "expanded"
        d = ROOT / series / f"{label}_{seed}"
        meta = read(d / "COMPLETED.json")
        assert (meta["seed"], meta["label"], meta["arm"]) == (seed, label, arm)
        assert sha(d / "answers.jsonl") == meta["answers"] and meta["test"] == sha(
            B / "data/test.json"
        )
        if seed:
            fit = (
                B / "jobs" / f"confirm--{arm}--{seed}"
                if series == "earlier"
                else ROOT / "fits" / f"{arm}_{seed}"
            )
            assert sha(fit / "COMPLETED.json") == meta["fit"]
        p = (label.startswith("closed"), label.endswith("_short"))
        assert prompts.setdefault(p, meta["prompt_ids"]) == meta["prompt_ids"]
        values = []
        for r, ref in zip(lines(d / "answers.jsonl"), test, strict=True):
            assert r["key"] == ref["key"] and r["paper_id"] == ref["paper_id"]
            n = len(r["ids"])
            assert n <= 96 and 2 not in r["ids"]
            scores = metrics(r["answer"], ref["aliases"])
            assert abs(scores["f1"] - r["f1"]) < 1e-8 and scores["em"] == r["em"]
            values.append([r["f1"], n, r["f16"], r["em"], r["nll"], n == 96])
        seen.setdefault(label if seed else "batch_" + label, {})[seed] = np.array(
            values, dtype=float
        )
    for label, panels in seen.items():
        if 0 in panels:
            data[label] = np.repeat(panels[0][None], 10, axis=0)
        else:
            data[label] = np.stack([panels[s] for s in SEEDS])
    assert len(data) == 32 and len(set(prompts.values())) == 4
    return data


def main(selection):
    data = load_rows(selection)
    zpath = ROOT / (selection + "_rows.npz")
    np.savez_compressed(zpath, **data)
    test = read(B / "data/test.json")
    papers = [x["paper_id"] for x in test]
    gid = data.pop("inv")
    assert np.array_equal(gid, np.unique(papers, return_inverse=True)[1])
    allq = np.ones(979, dtype=bool)
    hits = {k: data.pop("hits_" + k) for k in POL}
    assert [int(hits[k].sum()) for k in POL] == [265, 423, 504, 670]
    f = {k: x[:, :, 0] for k, x in data.items()}
    nll = {k: x[:, :, 4] for k, x in data.items()}
    stats = {}
    for k, a in data.items():
        stats[k] = dict(
            f1=float(a[:, :, 0].mean()),
            length=float(a[:, :, 1].mean()),
            prefix=float(a[:, :, 2].mean()),
            em=float(a[:, :, 3].mean()),
            limit=float(a[:, :, 5].sum() / 10),
            mean_nll=float(a[:, :, 4].mean())
            if np.isfinite(a[:, :, 4]).all()
            else None,
            seed_f1=a[:, :, 0].mean(1).tolist(),
        )
    print("validated fixed and refit inputs", len(stats), flush=True)
    annotated = [
        ("remote", "question"),
        ("remote", "constant"),
        ("remote", "zero"),
        ("remote", "remote_swap"),
        ("constant", "zero"),
        ("constant", "question"),
    ]
    ret = []
    for p in POL:
        ret.extend(
            [
                (p, "question"),
                (p, "constant"),
                (p, "zero"),
                (p, p + "_swap"),
                (p, "mean"),
                ("constant", p + "_swap"),
                ("constant", "mean"),
            ]
        )
    ev, q1 = simultaneous(annotated, f, papers, evidence, nll)
    retr, q2 = simultaneous(ret, f, papers, retrieval)
    assert len(retr) == 25  # constant minus mean repeats for each retrieval policy
    print("both max-statistic families verified", q1, q2, flush=True)
    cells = {"constant-question": (f["constant"] - f["question"], allq)}
    for p in POL:
        for role, mask in [("hit", hits[p]), ("miss", ~hits[p])]:
            cells[p + "_" + role] = (f[p] - f["constant"], mask)
    h = percent(cells, gid, 13, 2026122038)
    for p in POL:
        assert (
            abs(
                np.average(
                    [h[p + "_hit"][0], h[p + "_miss"][0]],
                    weights=[hits[p].sum(), (~hits[p]).sum()],
                )
                - retr[p + "-constant"][0]
            )
            < 1e-10
        )
    diff = percent(
        {p: (f[p] - f[p.replace("sfr", "tfidf")], allq) for p in ("sfr_k1", "sfr_k3")},
        gid,
        2,
        2026122040,
    )
    base = percent(
        {
            "direct": (f["closed_short"] - f["closed"], allq),
            "unmatched": (f["constant"] - f["closed_short"], allq),
        },
        gid,
        2,
        2026122041,
    )
    short = {}
    for p in ["remote"] + POL:
        val = f[p + "_short"] - f["constant_short"]
        short[p] = (val, allq)
        short[p + "_change"] = (val - (f[p] - f["constant"]), allq)
    for p in ["closed", "question"]:
        short["shared-" + p] = (f["constant_short"] - f[p + "_short"], allq)
    short = percent(short, gid, 12, 2026122246)
    alloc = {k: allocation(f[k], f["closed"], f["constant"]) for k in POL}
    robust = {
        k: float((f["batch_" + k] - f[k]).mean())
        for k in ("closed", "zero", "closed_short")
    }
    results = dict(
        rows=sha(zpath),
        draws=50000,
        values=stats,
        evidence=ev,
        retrieval=retr,
        critical=[q1, q2],
        subgroups=h,
        dense_lex=diff,
        prompts=base,
        short=short,
        allocation=alloc,
        batch_difference=robust,
    )
    save(ROOT / (selection + "_results.json"), results)
    for k in POL:
        print(
            k,
            "native",
            float((f[k] - f["closed"]).mean()),
            "shared",
            retr[k + "-constant"],
            "short",
            short[k],
            "489",
            alloc[k]["difference"],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("selection", choices=("expanded", "f1"))
    main(parser.parse_args().selection)
