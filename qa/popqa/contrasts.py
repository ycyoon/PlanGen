"""Two paired F1 comparison families and exploratory retention ratios on PopQA."""

import numpy as np

from qa.core import save

from .analysis import OUT, collect
from .paired import estimate, paired_draws

READERS = ("icae", "xrag")
FAMILIES = {
    "reader": {
        "D": ("document/normal", "document/zero"),
        "U": ("document/normal", "closed/normal"),
        "C": ("document/normal", "constant/normal"),
        "D_const": ("constant/normal", "constant/zero"),
        "swap_damage": ("document/normal", "document/donor"),
        "full_text_gap": ("full/normal", "document/normal"),
    },
    "intervention": {
        "constant_removal_damage": ("constant/normal", "constant/remove"),
        "document_removal_damage": ("document/normal", "document/remove"),
        "document_mean_replacement_damage": ("document/normal", "document/mean"),
        "constant_removed_minus_closed": ("constant/remove", "closed/normal"),
        "constant_removed_minus_zero": ("constant/remove", "constant/zero"),
        "document_mean_minus_zero": ("document/mean", "document/zero"),
    },
}


def ratio(x, arch, label):
    baseline = x[arch, "closed/normal"] if label == "gain" else 0
    denominator = x[arch, "full/normal"] - baseline
    assert np.all(denominator > 0)
    return 100 * (x[arch, "document/normal"] - baseline) / denominator


def analyze(values, groups):
    """All inputs have shape [five paired seeds, questions] in the same order."""
    assert all(v.shape == (5, len(groups)) and np.isfinite(v).all() for v in values.values())
    draws = paired_draws(values, groups)
    result = {}
    for name, pairs in FAMILIES.items():
        count = len(READERS) * len(pairs)
        result[name] = {}
        for arch in READERS:
            table = {}
            for label, (a, b) in pairs.items():
                a, b = (arch, a), (arch, b)
                delta = values[a] - values[b]
                table[label] = estimate(delta, draws[a] - draws[b], count)
                table[label]["seed_means"] = delta.mean(1).tolist()
            result[name][arch] = table

    means = {k: v.mean() for k, v in values.items()}
    result["retention_percent"] = {}
    for arch in READERS:
        ratios = {}
        for label in ("score", "gain"):
            point = ratio(means, arch, label)
            ratios[label] = estimate(point, ratio(draws, arch, label), 2 * len(READERS))
        result["retention_percent"][arch] = ratios
    return result


def main():
    values = {}
    groups = None
    for arch in READERS:
        scores, ids = collect(arch)
        assert groups is None or groups == ids
        groups = ids
        for pairs in FAMILIES.values():
            for pair in pairs.values():
                for key in pair:
                    values[arch, key] = scores[key][:, :, 0]
    save(OUT / "paired_f1.json", analyze(values, groups))


if __name__ == "__main__":
    main()
