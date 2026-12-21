"""Descriptive checks using observed answer scores. These rankings require gold answers."""

import argparse

import numpy as np
from scipy.stats import spearmanr

from qa.core import RUN, save

from .compare import compare


def ranking_diagnostics(root, predictions="predictions"):
    out = {}
    heldout = np.load(root / "inputs/features.npz")["roles"] == "confirmation"
    for arch in ("icae", "xrag"):
        data = np.load(root / "inputs" / f"{arch}.npz")
        d = data["document"][:, heldout]
        m = data["closed"][:, heldout]
        n = np.load(root / predictions / arch / "scores.npz")["native_f1"]
        out[arch] = dict(
            original_vs_document=float(np.mean([spearmanr(a, a - n).statistic for a in d])),
            matched_vs_document=float(
                np.mean([spearmanr(a, a - b).statistic for a, b in zip(d, m)])
            ),
            positive=(d > m).sum(1).tolist(),
            nonnegative=(d >= m).sum(1).tolist(),
        )
    return out


def half(doc, original, matched):
    # Keep both answer streams unchanged. Break exact ties by a hash of the fixed source index.
    n = doc.shape[1]
    keys = np.arange(n).astype(str)
    r = compare(dict(unadapted=doc - original, closed=doc - matched), keys, doc, matched, n // 2)
    return dict(
        n=n,
        k=n // 2,
        rho=r["closed"]["rho"],
        overlap=r["closed"]["common"] / (n // 2),
        original=r["unadapted"]["f1"],
        matched=r["closed"]["f1"],
        difference=r["closed"]["f1"] - r["unadapted"]["f1"],
        tie_averaged_difference=r["closed"]["expected_ties"] - r["unadapted"]["expected_ties"],
    )


def frozen(q, t):
    out = {}
    for policy in ("tfidf_k1", "sfr_k1", "tfidf_k3", "sfr_k3"):
        out[policy] = half(
            q[policy][:, :, 0] / 100, q["closed"][:, :, 0] / 100, q["constant"][:, :, 0] / 100
        )
    # Use the short instruction both when a passage is supplied and for the actual fallback.
    out["triviaqa"] = half(
        t[1, 2, None, :, 2] / 100, t[0, 0, None, :, 2] / 100, t[1, 0, None, :, 2] / 100
    )
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--single", action="store_true")
    single = parser.parse_args().single
    root = RUN / "selection"
    name = "single_predictions" if single else "predictions"
    save(
        root / ("single_rank_diagnostics.json" if single else "rank_diagnostics.json"),
        ranking_diagnostics(root, name),
    )
    qasper = np.load(RUN / "retrieval/qasper_rows.npz")
    trivia = np.load(RUN / "xrag/prompt_scores.npz")["scores"]
    save(root / "frozen_hindsight.json", frozen(qasper, trivia))
