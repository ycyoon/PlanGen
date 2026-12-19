from __future__ import annotations

import math

import numpy as np


def _paired_arrays(a, b) -> tuple[np.ndarray, np.ndarray]:
    aa = np.asarray(a, dtype=float)
    bb = np.asarray(b, dtype=float)
    if aa.shape != bb.shape:
        raise ValueError("paired arrays must have the same shape")
    return aa, bb


def paired_bootstrap_ci(
    a: np.ndarray,
    b: np.ndarray,
    n_boot: int = 10000,
    ci: float = 0.95,
    seed: int = 42,
) -> dict:
    aa, bb = _paired_arrays(a, b)
    diff = bb - aa
    rng = np.random.default_rng(seed)
    if diff.size == 0:
        return {"mean_diff": 0.0, "ci_low": 0.0, "ci_high": 0.0, "n": 0}
    idx = rng.integers(0, diff.size, size=(int(n_boot), diff.size))
    means = diff[idx].mean(axis=1)
    alpha = (1.0 - ci) / 2.0
    return {
        "mean_diff": float(diff.mean()),
        "ci_low": float(np.quantile(means, alpha)),
        "ci_high": float(np.quantile(means, 1.0 - alpha)),
        "n": int(diff.size),
    }


def paired_permutation_test(a, b, n_perm: int = 10000, seed: int = 42, iters: int | None = None) -> dict:
    aa, bb = _paired_arrays(a, b)
    if iters is not None:
        n_perm = iters
    diff = bb - aa
    if diff.size == 0:
        return {"observed": 0.0, "p_value": 1.0, "n_perm": int(n_perm)}
    observed = float(diff.mean())
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(int(n_perm), diff.size))
    perm = (signs * diff).mean(axis=1)
    p = float((np.abs(perm) >= abs(observed)).mean())
    return {"observed": observed, "p_value": p, "n_perm": int(n_perm)}


def paired_cohens_d(a, b) -> float:
    aa, bb = _paired_arrays(a, b)
    diff = bb - aa
    sd = float(diff.std(ddof=1)) if diff.size > 1 else 0.0
    return float(diff.mean() / sd) if sd > 0 else (math.inf if diff.mean() > 0 else 0.0)


def cliffs_delta(a, b) -> float:
    aa = np.asarray(a, dtype=float).reshape(-1)
    bb = np.asarray(b, dtype=float).reshape(-1)
    if aa.size == 0 or bb.size == 0:
        return 0.0
    greater = 0
    less = 0
    for x in aa:
        greater += int((x > bb).sum())
        less += int((x < bb).sum())
    return float((greater - less) / (aa.size * bb.size))


def paired_summary(a, b, seed: int = 42) -> dict:
    aa, bb = _paired_arrays(a, b)
    return {
        "a_mean": float(aa.mean()) if aa.size else 0.0,
        "a_std": float(aa.std(ddof=1)) if aa.size > 1 else 0.0,
        "b_mean": float(bb.mean()) if bb.size else 0.0,
        "b_std": float(bb.std(ddof=1)) if bb.size > 1 else 0.0,
        "bootstrap": paired_bootstrap_ci(aa, bb, n_boot=1000, seed=seed),
        "permutation": paired_permutation_test(aa, bb, n_perm=1000, seed=seed),
        "paired_cohens_d": paired_cohens_d(aa, bb),
        "cliffs_delta": cliffs_delta(aa, bb),
    }
