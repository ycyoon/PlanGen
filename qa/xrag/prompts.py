import numpy as np

from qa.core import RUN, lines, read, save, sha

from .native_scores import clean
from .scoring import scores

D = RUN / "xrag"


def main():
    panel = read(D / "data/triviaqa.json")
    n = len(panel)
    styles = ["original", "short"]
    modes = ["closed", "nonsense", "document"]
    metrics = ["match", "em", "f1", "length"]
    x = np.full((2, 3, n, 4), np.nan)
    raw = x.copy()
    padding = np.zeros((2, 3), int)
    eos = np.zeros((2, 3, n, 4))
    for a, style in enumerate(styles):
        folder = D / "jobs" / ("triviaqa_" + style)
        f = folder / "answers.jsonl"
        assert sha(f) == read(folder / "COMPLETED.json")["files"][f.name]
        for r in lines(f):
            if r["condition"] not in modes:
                continue
            b = modes.index(r["condition"])
            i = r["index"]
            assert np.isnan(x[a, b, i, 0]) and panel[i]["key"] == r["key"]
            s = scores(r["answer"], panel[i]["aliases"])
            assert all(abs(r[k] - s[k]) < 1e-8 for k in metrics[:3])
            raw[a, b, i] = [s[k] for k in metrics[:3]] + [r["generated_token_count"]]
            clean_scores = scores(clean(r["answer"]), panel[i]["aliases"])
            x[a, b, i] = [clean_scores[k] for k in metrics[:3]] + [r["generated_token_count"]]
            padding[a, b] += "<pad>" in r["answer"]
            if r["answer"].endswith("</s>"):
                m = scores(r["answer"].removesuffix("</s>").strip(), panel[i]["aliases"])
                eos[a, b, i] = [m[k] - s[k] for k in metrics[:3]] + [1.0]
    assert np.isfinite(x).all()
    groups, inv = np.unique([r["passage_id"] for r in panel], return_inverse=True)
    m = len(groups)
    assert m == 10984
    contrasts = {}
    for j, mode in [(1, "nonsense"), (2, "document")]:
        for a, st in enumerate(styles):
            contrasts[mode + "_" + st] = x[a, j] - x[a, 0]
        contrasts[mode + "_change"] = contrasts[mode + "_short"] - contrasts[mode + "_original"]
    v = np.hstack([a[:, [0, 2]] for a in contrasts.values()])
    assert v.shape == (n, 12)
    agg = np.array([np.bincount(inv, weights=c) for c in v.T] + [np.bincount(inv)])
    rng = np.random.default_rng(2026122042)
    rep = []
    for _ in range(200):
        ix = rng.integers(0, m, size=(250, m))
        z = np.stack([a[ix].sum(1) for a in agg], 1)
        rep.append(z[:, :12] / z[:, 12:])
    a = np.vstack(rep)
    assert a.shape == (50000, 12)
    np.savez_compressed(D / "trivia_draws.npz", rep=a)
    low, high = np.quantile(a, [0.025 / 12, 1 - 0.025 / 12], axis=0)
    family = {
        k: {
            k2: [v[:, i * 2 + j].mean(), low[i * 2 + j], high[i * 2 + j]]
            for j, k2 in enumerate(["match", "f1"])
        }
        for i, k in enumerate(contrasts)
    }
    absolute = {
        s: {c: x[a, b].mean(0).tolist() for b, c in enumerate(modes)} for a, s in enumerate(styles)
    }
    gaps = {k: r.mean(0).tolist() for k, r in contrasts.items()}

    np.savez_compressed(D / "prompt_scores.npz", scores=x, raw=raw, passages=inv)
    save(
        D / "prompt_effects.json",
        dict(
            metrics=metrics,
            scoring="Strip decoded special tokens before scoring. Length counts raw retokenized output.",
            raw=raw.mean(2).tolist(),
            padding=padding.tolist(),
            absolute=absolute,
            delta=gaps,
            intervals=family,
            terminal_eos_change=eos.mean(2).tolist(),
            terminal_eos_columns=["match", "em", "f1", "fraction_with_suffix"],
        ),
    )


if __name__ == "__main__":
    main()
