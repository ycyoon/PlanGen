"""Paired seed/component uncertainty retaining question-weighted estimands."""

from functools import lru_cache

import numpy as np


@lru_cache(maxsize=2)
def draws_for_shape(seeds, groups, draws, seed):
    rng = np.random.default_rng(seed)
    batches = []
    for start in range(0, draws, 128):
        n = min(128, draws - start)
        sw = rng.multinomial(seeds, np.ones(seeds) / seeds, size=n) / seeds
        gw = rng.multinomial(groups, np.ones(groups) / groups, size=n).astype(np.uint16)
        batches.append((sw, gw))
    return batches


def interval(values, groups, comparisons=1, draws=20000, seed=112626):
    values = np.asarray(values, dtype=np.float64)
    assert values.ndim == 2 and values.shape[1] == len(groups) and np.isfinite(values).all()
    names = sorted(set(groups))
    lookup = {name: i for i, name in enumerate(names)}
    group_index = np.array([lookup[g] for g in groups])
    counts = np.bincount(group_index, minlength=len(names))
    sums = np.stack([np.bincount(group_index, weights=v, minlength=len(names)) for v in values])
    samples = []
    for seed_weights, group_weights in draws_for_shape(values.shape[0], len(names), draws, seed):
        means = seed_weights @ sums
        samples.extend(((means * group_weights).sum(1) / (group_weights @ counts)).tolist())
    alpha = 0.05 / comparisons
    low, high = np.quantile(samples, [alpha / 2, 1 - alpha / 2])
    return dict(
        mean=float(values.mean()),
        low=float(low),
        high=float(high),
        confidence=1 - alpha,
        draws=draws,
        paired_seeds=values.shape[0],
        question_components=len(names),
        questions=values.shape[1],
        estimand="Question-weighted mean, resampling paired seeds and question/document components",
    )
