"""Input-only donor selection, cache verification, and immutable scientific freeze."""

import hashlib
from collections import Counter

from qa.core import freeze, identity, now, read, save, sha, sources

from .common import DATASETS, ENCODER, OUT, SEED, alias_present, jobs, panel_path


def prepare():
    import transformers
    from transformers import AutoTokenizer

    assert transformers.__version__ == "4.48.2"
    assert not (OUT / "SOURCE_MANIFEST.json").exists(), "Already frozen"
    tok = AutoTokenizer.from_pretrained(str(ENCODER), local_files_only=True)
    inputs = {}
    summaries = {}
    for dataset, expected_n in DATASETS.items():
        source = panel_path(dataset)
        panel = read(source)
        assert len(panel) == expected_n
        inputs[str(source)] = sha(source)
        lengths = [len(tok(r["passage"], max_length=180, truncation=True).input_ids) for r in panel]
        bins = {}
        for i, length in enumerate(lengths):
            bins.setdefault(length // 10, []).append(i)
        # One random ordering, independent of targets and all model outputs.
        for b in bins:
            bins[b].sort(
                key=lambda i: hashlib.sha256(f"{SEED}:{dataset}:{panel[i]['key']}".encode()).hexdigest()
            )
        result = []
        distances = Counter()
        historical_pass = 0
        for i, row in enumerate(panel):
            assert all(a.strip() for a in row["aliases"]), (dataset, i, "empty alias")
            selected = []
            seen_ids = set()
            target_bin = lengths[i] // 10
            # Rotate the random order independently per target to avoid a universal donor.
            offset_seed = int(
                hashlib.sha256(f"{SEED}:{dataset}:target:{row['key']}".encode()).hexdigest(), 16
            )
            for b in sorted(bins, key=lambda b: (abs(b - target_bin), b)):
                candidates = bins[b]
                offset = offset_seed % len(candidates)
                for j in candidates[offset:] + candidates[:offset]:
                    donor = panel[j]
                    if donor["passage_id"] == row["passage_id"] or donor["passage_id"] in seen_ids:
                        continue
                    if donor["passage"] == row["passage"] or donor["question"] == row["question"]:
                        continue
                    if alias_present(row["aliases"], donor["passage"]):
                        continue
                    selected.append(j)
                    seen_ids.add(donor["passage_id"])
                    distances[abs(b - target_bin)] += 1
                    if len(selected) == 3:
                        break
                if len(selected) == 3:
                    break
            assert len(selected) == 3, ("Insufficient donor pool", dataset, i)
            passes = [not alias_present(row["aliases"], panel[j]["passage"]) for j in row["donors"]]
            historical_pass += sum(passes)
            result.append(
                dict(
                    index=i,
                    key=row["key"],
                    passage_id=row["passage_id"],
                    encoder_tokens=lengths[i],
                    old_donors=row["donors"],
                    old_alias_excluded=passes,
                    excluded_donors=selected,
                    excluded_encoder_tokens=[lengths[j] for j in selected],
                    canonical_answer=row["aliases"][0].strip(),
                )
            )
            if i % 200 == 0:
                save(
                    OUT / "preparation_progress.json",
                    dict(time=now(), dataset=dataset, completed=i, total=len(panel), **identity()),
                )
        dest = OUT / "data" / (dataset + ".json")
        save(dest, result)
        inputs[str(dest)] = sha(dest)
        summaries[dataset] = dict(
            questions=len(panel),
            original_donor_pairs=3 * len(panel),
            original_pairs_passing_alias_exclusion=historical_pass,
            new_donor_bin_distances=dict(distances),
        )

    save(OUT / "INPUTS.json", dict(files=inputs))
    save(OUT / "INPUT_AUDIT.json", summaries)
    save(OUT / "JOBS.json", jobs())
    freeze(OUT / "SOURCE_MANIFEST.json", sources())


if __name__ == "__main__":
    prepare()
