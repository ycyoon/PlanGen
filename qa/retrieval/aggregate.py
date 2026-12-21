"""All four policies, all seeds, all predeclared F1 contrasts; no sign selection."""

import argparse
import collections
import json
import math
import re
import string

import numpy as np

from qa.core import now, read, save, sha

from .common import (
    OUT,
    PARENT,
    POLICIES,
    SEEDS,
    donor_indices,
    jobs,
    verify,
    verify_inputs,
)

EFFECTS = ("U_question", "C_constant", "D_zero", "D_swap", "D_mean", "D_swap_minus_C", "D_mean_minus_C")


def records(path):
    return [json.loads(x) for x in path.read_text().splitlines()]


def independent_score(prediction, aliases):
    def tokenize(text):
        s = "".join(c for c in text.lower() if c not in string.punctuation)
        return re.sub(r"\b(a|an|the)\b", " ", s).split()

    p = tokenize(prediction)
    scores = []
    exact = []
    for gold in aliases:
        a = tokenize(gold)
        pc = collections.Counter(p)
        ac = collections.Counter(a)
        overlap = sum(min(pc[t], ac.get(t, 0)) for t in pc)
        scores.append(200.0 * overlap / (len(p) + len(a)) if overlap else 0.0)
        exact.append(100.0 * (p == a))
    return max(scores), max(exact)


def load_raw(directory, condition, labels, parent=False, check=False):
    receipt = read(directory / "COMPLETED.json")
    path = directory / (condition + ".jsonl")
    assert sha(path) == receipt["raw_sha256"][condition]
    assert receipt["source_sha256"] == sha((PARENT if parent else OUT) / "SOURCE_MANIFEST.json")
    assert receipt["inputs_sha256"] == sha((PARENT if parent else OUT) / "INPUTS.json")
    raw = records(path)
    assert len(raw) == len(labels)
    donors = donor_indices(labels)
    for i, (r, y) in enumerate(zip(raw, labels)):
        assert r["key"] == y["key"] and r["paper_id"] == y["paper_id"]
        assert r["target_ids"] == y["target_ids"] and r["canonical"] == y["canonical"]
        assert r["evidence_sha256"] == y["evidence_sha256"]
        assert all(math.isfinite(r[k]) for k in ("f1", "em", "nll"))
        if condition == "swap":
            assert r["partner"] == labels[donors[i]]["key"]
        if check:
            f1, em = independent_score(r["prediction"], y["aliases"])
            assert abs(f1 - r["f1"]) < 1e-12 and em == r["em"]
            r = dict(r, f1=f1, em=em)
            raw[i] = r
    return raw


def bootstrap(a, groups, check=False, draws=50000):
    ns, ni, ne = a.shape
    labels = sorted(set(groups))
    lookup = {x: i for i, x in enumerate(labels)}
    sums = np.zeros((ns, len(labels), ne))
    counts = np.zeros(len(labels))
    for i, g in enumerate(groups):
        sums[:, lookup[g]] += a[:, i]
        counts[lookup[g]] += 1
    rng = np.random.default_rng(202610117)
    samples = []
    for begin in range(0, draws, 64):
        n = min(64, draws - begin)
        ss = rng.integers(ns, size=(n, ns))
        pp = rng.integers(len(labels), size=(n, len(labels)))
        if check:
            v = sums[ss].sum(1)
            num = v[np.arange(n)[:, None], pp].sum(1)
            den = ns * counts[pp].sum(1)
        else:
            sw = np.array([np.bincount(s, minlength=ns) for s in ss])
            pw = np.array([np.bincount(p, minlength=len(labels)) for p in pp])
            num = (np.einsum("bs,spe->bpe", sw, sums) * pw[:, :, None]).sum(1)
            den = ns * (pw * counts).sum(1)
        samples.append(num / den[:, None])
    b = np.concatenate(samples)
    point = a.mean((0, 1))
    se = b.std(0, ddof=1)
    active = se > 1e-12
    q = float(np.quantile(np.max(np.abs((b[:, active] - point[active]) / se[active]), axis=1), 0.95))
    return point, np.column_stack((point - q * se, point + q * se)), q


def analysis(check=False):
    verify()
    verify_inputs()
    labels = read(PARENT / "data/test.json")
    values = []
    absolute = {}
    per_seed = {}
    for seed in SEEDS:
        refs = {
            a: load_raw(PARENT / "jobs" / f"confirm--{a}--{seed}", "intact", labels, True, check)
            for a in ("remote", "question", "constant")
        }
        zero = load_raw(PARENT / "jobs" / f"confirm--remote--{seed}", "zeroed", labels, True, check)
        mean = load_raw(OUT / "jobs" / f"mean--{seed}", "mean", labels, False, check)

        def vector(raw):
            return np.array([r["f1"] for r in raw])

        def summary(raw):
            return {
                **{k: float(np.mean([r[k] for r in raw])) for k in ("f1", "em", "nll")},
                "generated_tokens": float(np.mean([len(r["prediction_ids"]) for r in raw])),
            }

        seed_abs = {a: summary(r) for a, r in refs.items()}
        seed_abs.update(zero=summary(zero), training_mean=summary(mean))
        q, c, z, m = (vector(r) for r in (refs["question"], refs["constant"], zero, mean))
        cols = []
        for policy in POLICIES:
            d = OUT / "jobs" / f"eval--{policy}--{seed}"
            intact = load_raw(d, "intact", labels, False, check)
            swap = load_raw(d, "swap", labels, False, check)
            a, s = vector(intact), vector(swap)
            # Direct contrasts included, not inferred from significance/non-significance.
            cols.extend([a - q, a - c, a - z, a - s, a - m, c - s, c - m])
            seed_abs[policy + "/intact"] = summary(intact)
            seed_abs[policy + "/swap"] = summary(swap)
        mat = np.stack(cols, axis=1)
        values.append(mat)
        absolute[str(seed)] = seed_abs
    a = np.stack(values)
    names = [p + "/" + e for p in POLICIES for e in EFFECTS]
    point, ci, critical = bootstrap(a, [r["paper_id"] for r in labels], check)
    effects = {
        n: dict(estimate=float(point[i]), simultaneous_ci95=ci[i].tolist(), margin=2)
        for i, n in enumerate(names)
    }
    decisions = {}
    for p in POLICIES:
        high = lambda e: effects[p + "/" + e]["simultaneous_ci95"][1]
        low = lambda e: effects[p + "/" + e]["simultaneous_ci95"][0]
        decisions[p] = dict(
            strong_prespecified_counterexample=(
                high("C_constant") < -2
                and high("U_question") < -2
                and low("D_swap") > 2
                and low("D_mean") > 2
            ),
            interpretation="Empirical deployment criterion only, not automatic full W2 resolution",
        )
    for s, mat in zip(SEEDS, a):
        per_seed[str(s)] = dict(zip(names, mat.mean(0).tolist()))
    return dict(
        effects=effects,
        absolute=absolute,
        per_seed=per_seed,
        decision=decisions,
        family=28,
        draws=50000,
        critical_value=critical,
        items=len(labels),
        papers=len({r["paper_id"] for r in labels}),
        scope="Oracle-trained fixed compressor under actual retrieval; original test reused. No claim that retrieved-input retraining fails.",
        secondary="EM/NLL/length are absolute descriptive scores only.",
    ), a


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result, values = analysis(args.check)
    if args.check:
        old = read(OUT / "RESULTS.json")
        assert result["decision"] == old["decision"]
        for n, r in result["effects"].items():
            assert abs(r["estimate"] - old["effects"][n]["estimate"]) < 1e-10
            assert (
                np.max(np.abs(np.array(r["simultaneous_ci95"]) - old["effects"][n]["simultaneous_ci95"]))
                < 1e-8
            )
        assert result["absolute"] == old["absolute"]
        save(
            OUT / "INDEPENDENT_CHECK.json",
            dict(
                time=now(),
                status="passed",
                results_sha256=sha(OUT / "RESULTS.json"),
                independent_raw_text_rescoring=True,
                alternative_indexed_bootstrap=True,
                family=28,
                draws=50000,
                checked_receipts={n: sha(OUT / "jobs" / n / "COMPLETED.json") for n in jobs()},
            ),
        )
    else:
        np.savez_compressed(OUT / "paired_effects.npz", effects=values)
        save(
            OUT / "RESULTS.json",
            dict(time=now(), source_sha256=verify(), inputs_sha256=sha(OUT / "INPUTS.json"), **result),
        )


if __name__ == "__main__":
    main()
