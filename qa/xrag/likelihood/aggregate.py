"""Paired cluster inference for the four frozen likelihood contrasts."""

import json

import numpy as np

from qa.core import now, read, save, sha

from .common import (
    CONDITIONS,
    DATASETS,
    OUT,
    SEED,
    SHARDS,
    jobs,
    panel_path,
    verify_inputs,
    verify_sources,
)


def load_rows():
    values = {d: np.full((n, len(CONDITIONS)), np.nan) for d, n in DATASETS.items()}
    sums = {d: np.full((n, len(CONDITIONS)), np.nan) for d, n in DATASETS.items()}
    first = {d: np.full_like(v, np.nan) for d, v in values.items()}
    targets = {d: [None] * n for d, n in DATASETS.items()}
    files = {}
    for name, job in jobs().items():
        folder = OUT / "jobs" / name
        receipt = read(folder / "COMPLETED.json")
        assert receipt["source_sha256"] == verify_sources()
        config = read(folder / "CONFIG.json")
        assert config["input_sha256"] == sha(OUT / "INPUTS.json")
        assert config["batch_size"] == 1 and not config["eos_scored"]
        assert config["answer_selection"].endswith("alias tokenized together")
        for f, digest in receipt["files"].items():
            assert sha(folder / f) == digest, (name, f)
        path = folder / "answers.jsonl"
        files[str(path)] = sha(path)
        count = 0
        for line in path.open():
            row = json.loads(line)
            d, i, c = row["dataset"], row["index"], CONDITIONS.index(row["condition"])
            assert d == job["dataset"] and i % SHARDS == job["shard"]
            ids = row["answer_token_ids"]
            losses = row["token_nll"]
            assert ids and len(ids) == len(losses) and np.isfinite(losses).all()
            assert targets[d][i] is None or targets[d][i] == ids
            targets[d][i] = ids
            assert abs(sum(losses) / len(ids) - row["mean_nll"]) < 1e-5
            assert np.isclose(sum(losses), row["sum_nll"], rtol=1e-6, atol=1e-6)
            first[d][i, c] = losses[0]
            assert np.isnan(values[d][i, c]), ("Duplicate row", name, i, c)
            values[d][i, c] = row["mean_nll"]
            sums[d][i, c] = row["sum_nll"]
            count += 1
        assert count == receipt["rows"]
    assert all(np.isfinite(v).all() for v in values.values())
    sizes = {d: np.array([len(ids) for ids in rows]) for d, rows in targets.items()}
    return values, sums, first, sizes, files


def contrasts(matrix):
    old = matrix[:, 4:7].mean(axis=1)
    excluded = matrix[:, 7:10].mean(axis=1)
    return np.column_stack(
        (matrix[:, 0] - excluded, matrix[:, 1] - excluded, excluded - matrix[:, 3], old - excluded)
    )


def bootstrap_effects(effects, cluster_ids, seed, draws=50000):
    unique, inverse = np.unique(np.asarray(cluster_ids).astype(str), return_inverse=True)
    totals = np.zeros((len(unique), effects.shape[1]))
    counts = np.bincount(inverse)
    np.add.at(totals, inverse, effects)
    rng = np.random.default_rng(seed)
    result = np.empty((draws, effects.shape[1]))
    # Bounded memory even for the full TriviaQA passage cohort.
    for begin in range(0, draws, 100):
        ids = rng.integers(0, len(unique), (min(100, draws - begin), len(unique)))
        result[begin : begin + len(ids)] = (
            totals[ids].sum(axis=1) / counts[ids].sum(axis=1)[:, None]
        )
    return result


def interval_table(estimate, samples, adjusted):
    names = (
        "closed_minus_excluded",
        "zero_minus_excluded",
        "excluded_minus_document",
        "historical_minus_excluded",
    )
    result = {}
    for k, name in enumerate(names):
        r = dict(
            estimate=float(estimate[k]),
            ordinary95=np.quantile(samples[:, k], [0.025, 0.975]).tolist(),
        )
        if adjusted:
            r["bonferroni_four_98_75"] = np.quantile(samples[:, k], [0.00625, 0.99375]).tolist()
        result[name] = r
    return result


def aggregate():
    verify_sources()
    verify_inputs()
    values, sums, first, sizes, files = load_rows()
    estimates, samples, datasets = [], [], {}
    bootstrap = {}
    for k, (d, matrix) in enumerate(values.items()):
        panel = read(panel_path(d))
        effects = contrasts(matrix)
        draws = bootstrap_effects(effects, [r["passage_id"] for r in panel], SEED + k)
        estimates.append(effects.mean(axis=0))
        samples.append(draws)
        bootstrap[d] = draws
        # Divide both contributions by the full answer length before averaging.
        head = first[d] / sizes[d][:, None]
        tail = (sums[d] - first[d]) / sizes[d][:, None]
        np.testing.assert_allclose(head + tail, matrix, atol=1e-5)
        multi = sizes[d] > 1
        later = (sums[d][multi] - first[d][multi]) / (sizes[d][multi, None] - 1)
        positions = {
            "first_token": first[d],
            "later_tokens_multitoken_answers": later,
            "first_contribution": head,
            "later_contribution": tail,
        }
        datasets[d] = dict(
            multitoken_questions=int(multi.sum()),
            token_position={
                label: dict(
                    absolute=dict(zip(CONDITIONS, x.mean(0).tolist(), strict=True)),
                    contrasts=contrasts(x).mean(0).tolist(),
                )
                for label, x in positions.items()
            },
            questions=len(matrix),
            clusters=len({r["passage_id"] for r in panel}),
            absolute_mean_nll=dict(zip(CONDITIONS, matrix.mean(axis=0).tolist(), strict=True)),
            secondary_effects=interval_table(effects.mean(axis=0), draws, False),
            secondary_answer_sum_nll_effects=dict(
                zip(
                    (
                        "closed_minus_excluded",
                        "zero_minus_excluded",
                        "excluded_minus_document",
                        "historical_minus_excluded",
                    ),
                    contrasts(sums[d]).mean(axis=0).tolist(),
                    strict=True,
                )
            ),
        )
    mean = np.mean(estimates, axis=0)
    pooled = np.mean(samples, axis=0)
    bootstrap["equal_dataset_primary"] = pooled
    primary = interval_table(mean, pooled, True)
    np.savez_compressed(OUT / "BOOTSTRAP.npz", **bootstrap)
    save(
        OUT / "RESULTS.json",
        dict(
            time=now(),
            status="awaiting_independent_check",
            datasets=datasets,
            primary=primary,
            position_contrasts={
                label: dict(
                    zip(
                        primary,
                        np.mean(
                            [v["token_position"][label]["contrasts"] for v in datasets.values()], 0
                        ).tolist(),
                        strict=True,
                    )
                )
                for label in positions
            },
            raw_files=files,
            source_sha256=verify_sources(),
            input_sha256=sha(OUT / "INPUTS.json"),
            scope="Fixed checkpoint, fixed donors, reused public tests, teacher-forced first official alias. Positive values follow each named contrast; no generation accuracy or unique semantic attribution.",
        ),
    )


if __name__ == "__main__":
    aggregate()
