import json

import numpy as np

from qa.core import RUN, read, save, sha
from qa.popqa.bootstrap import interval

OUT = RUN / "xrag"


def checked(name, filename):
    folder = OUT / "jobs" / name
    receipt = read(folder / "COMPLETED.json")
    path = folder / filename
    assert sha(path) == receipt["files"][str(path)]
    return (
        [json.loads(line) for line in path.read_text().splitlines()]
        if path.suffix == ".jsonl"
        else read(path)
    )


def public(folder):
    from .native import panel_for

    modes = [
        "closed",
        "document",
        "zero",
        "topic_donor",
        "unrelated_donor",
        "shuffled_donor",
        "nonsense",
    ]
    results = {}
    for dataset in ["triviaqa", "nq_open", "webqa"]:
        panel = panel_for(dataset)
        rows = []
        for shard in range(8):
            rows += checked(f"C3_eval_{dataset}_{shard}", "PREDICTIONS.jsonl")
        lookup = {(r["index"], r["condition"]): r for r in rows}
        assert len(lookup) == len(panel) * 7
        groups = [r["passage_id"] for r in panel]
        arrays = {}
        absolute = {}
        prefixes = {}
        strata = {}
        for mode in modes:
            selected = [lookup[i, mode] for i in range(len(panel))]
            arrays[mode] = {
                m: np.array([[r["score"][m] * 100 for r in selected]]) for m in ["match", "em", "f1"]
            }
            absolute[mode] = {m: float(v.mean()) for m, v in arrays[mode].items()}
            absolute[mode]["mean_generated_tokens"] = float(np.mean([r["length"] for r in selected]))
            prefixes[mode] = {
                str(k): {
                    m: float(100 * np.mean([r["first_k"][str(k)][m] for r in selected]))
                    for m in ["match", "em", "f1"]
                }
                for k in [1, 4, 8, 16]
            }
            strata[mode] = {}
            for low, high in [(0, 0), (1, 1), (2, 4), (5, 8), (9, 16), (17, 32), (33, 100)]:
                part = [r for r in selected if low <= r["length"] <= high]
                strata[mode][f"{low}-{high}"] = dict(
                    n=len(part),
                    **(
                        {
                            m: float(100 * np.mean([r["score"][m] for r in part]))
                            for m in ["match", "em", "f1"]
                        }
                        if part
                        else {}
                    ),
                )
        effects = {}
        comparisons = [("document_minus_closed", "document", "closed"), ("D_zero", "document", "zero")]
        for donor in modes[3:]:
            comparisons.extend(
                [
                    (donor + "_minus_closed", donor, "closed"),
                    ("document_minus_" + donor, "document", donor),
                ]
            )
        for name, a, b in comparisons:
            effects[name] = {
                m: interval(arrays[a][m] - arrays[b][m], groups, comparisons=30)
                for m in ["match", "em", "f1"]
            }
        ratios = {}
        for donor in modes[3:]:
            ratios[donor] = {
                m: (absolute[donor][m] - absolute["closed"][m])
                / (absolute["document"][m] - absolute["closed"][m])
                if abs(absolute["document"][m] - absolute["closed"][m]) > 1e-12
                else None
                for m in ["match", "em", "f1"]
            }
        results[dataset] = dict(
            questions=len(panel),
            passage_clusters=len(set(groups)),
            absolute=absolute,
            effects=effects,
            first_k_scores=prefixes,
            length_strata=strata,
            donor_boost_divided_by_document_boost=ratios,
        )
    return dict(
        results=results,
        weights="single fixed public xRAG checkpoint; no training-seed inference",
        intervals="Paired original top1-passage clusters, conditioned on the fixed donor pool;30-effect family across three datasets. Match primary; EM/F1 separate secondary metric families.",
        caveats=[
            "First-k and length strata are descriptive; strata condition on treatment-dependent output length.",
            "Donor boost ratios are performance contrasts, not percentages of unique causal information.",
            "Topic matching is an automatic cosine proxy; similar or ordered donor effects alone do not prove format-only or semantic causation.",
            "Released retrieval/runtime setting is not an exact replay of every original-paper result.",
        ],
    )


if __name__ == "__main__":
    save(OUT / "RESULTS.json", public(OUT))
