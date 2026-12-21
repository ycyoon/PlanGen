import numpy as np


def paired_draws(values, groups, draws=20000):
    """One set of crossed seed/component draws, shared by every supplied effect."""
    keys = list(values)
    names = sorted(set(groups))
    lookup = {g: i for i, g in enumerate(names)}
    idx = np.array([lookup[g] for g in groups])
    count = np.bincount(idx)
    arrays = np.stack([values[k] for k in keys], axis=1)
    assert arrays.shape[0] == 5 and arrays.shape[2] == len(groups)
    sums = np.stack(
        [[np.bincount(idx, weights=v, minlength=len(names)) for v in seed] for seed in arrays]
    )
    rng = np.random.default_rng(112626)
    samples = []
    for start in range(0, draws, 128):
        n = min(128, draws - start)
        sw = rng.multinomial(5, np.ones(5) / 5, size=n) / 5
        gw = rng.multinomial(len(names), np.ones(len(names)) / len(names), size=n)
        weighted = np.einsum("bs,skg->bkg", sw, sums, optimize=True)
        samples.append(np.einsum("bkg,bg->bk", weighted, gw) / (gw @ count)[:, None])
    result = np.concatenate(samples)
    return {k: result[:, i] for i, k in enumerate(keys)}


def estimate(values, samples, comparisons):
    low, high = np.quantile(samples, [0.025 / comparisons, 1 - 0.025 / comparisons])
    return dict(
        mean=float(np.mean(values)),
        low=float(low),
        high=float(high),
        confidence=1 - 0.05 / comparisons,
        comparisons=comparisons,
        draws=len(samples),
    )


def stopping(tokens, eos_id):
    # The frozen Reader.generate stops at EOS or 64 emitted non-EOS tokens only.
    assert len(tokens) <= 64 and eos_id not in tokens
    return "max_length" if len(tokens) == 64 else "eos"
