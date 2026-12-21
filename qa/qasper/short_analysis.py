import numpy as np

from qa.core import RUN, lines, read, save


def main():
    C = RUN / "qasper"
    raw = np.load(RUN / "retrieval/qasper_rows.npz")
    old = list(lines(C / "jobs/reference--test/closed.jsonl"))
    items = read(C / "data/test.json")
    short = list(lines(C / "short/answers.jsonl"))
    assert [r["key"] for r in short] == [r["key"] for r in items]
    x = np.asarray([[r["f1"], r["length"], r["f16"], r["em"]] for r in short])
    groups, inv = np.unique([r["paper_id"] for r in items], return_inverse=True)
    assert len(groups) == 388
    origin = raw["closed"][0]
    shared = raw["constant"]
    np.testing.assert_allclose(origin[:, 0], [r["f1"] for r in old])
    r1 = x[:, 0] - origin[:, 0]
    r2 = shared[:, :, 0] - x[:, 0]
    agg = np.array([np.bincount(inv, weights=z) for z in [np.ones(979), r1, *r2]]).T
    rep = []
    rng = np.random.default_rng(2026122041)
    for _ in range(50):
        papers = rng.multinomial(388, np.full(388, 1 / 388), 1000)
        seeds = rng.multinomial(10, np.full(10, 0.1), 1000)
        vals = papers @ agg
        rep.append(np.c_[vals[:, 1] / vals[:, 0], (seeds * vals[:, 2:]).sum(1) / (10 * vals[:, 0])])
    lo, hi = np.quantile(np.vstack(rep), [0.025 / 2, 1 - 0.025 / 2], axis=0)

    save(
        C / "short/intervals.json",
        dict(
            short_gain=[r1.mean(), lo[0], hi[0]],
            shared_over_short=[r2.mean(), lo[1], hi[1]],
            draws=50000,
        ),
    )


if __name__ == "__main__":
    main()
