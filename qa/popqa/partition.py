"""Deterministic entity, question and Wikipedia-page disjoint partitions."""

import collections
import hashlib
import json

from qa.core import ASSETS, now, save, sha

from .map_corpus import digest
from .prepare_inputs import OUT, normal


def main():
    assert not (OUT / "SPLIT.json").exists(), "Partition is immutable once created."
    assert (OUT / "corpus/COMPLETED.json").exists() and (OUT / "inputs/COMPLETED.json").exists()
    rows = json.loads((OUT / "data/encoder_inputs.json").read_text())
    raw = json.loads((ASSETS / "raw/popqa.json").read_text())
    mapping = json.loads((OUT / "corpus/PAGE_MAP.json").read_text())
    parent = list(range(len(rows)))
    seen = {}
    row_keys = {}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, row in enumerate(rows):
        keys = {"entity:" + row["entity"], "question:" + normal(row["question"])}
        for passage in raw[row["index"]]["passages"][:10]:
            matches = mapping[digest(passage)]
            keys.update("page:" + normal(x["title"]) for x in matches)
        row_keys[row["index"]] = keys
        for key in keys:
            if key in seen:
                parent[find(i)] = find(seen[key])
            else:
                seen[key] = i
    groups = collections.defaultdict(list)
    for i, row in enumerate(rows):
        groups[find(i)].append(row["index"])

    def group_hash(indices):
        return hashlib.sha256(
            ("journal-20261126:" + ",".join(map(str, sorted(indices)))).encode()
        ).hexdigest()

    ordered = sorted(groups.values(), key=lambda ids: (-len(ids), group_hash(ids)))
    target = {"train": round(0.60 * len(rows)), "development": round(0.15 * len(rows))}
    target["confirmation"] = len(rows) - sum(target.values())
    allocated = {k: [] for k in target}
    details = {}
    for ids in ordered:
        split = max(target, key=lambda k: target[k] - len(allocated[k]))
        allocated[split].extend(ids)
        for i in ids:
            details[str(i)] = dict(split=split, group=group_hash(ids))
    keys = {k: set().union(*(row_keys[i] for i in ids)) for k, ids in allocated.items()}
    intersections = {
        a + ":" + b: len(keys[a] & keys[b])
        for a, b in [
            ("train", "development"),
            ("train", "confirmation"),
            ("development", "confirmation"),
        ]
    }
    assert not any(intersections.values()), intersections
    assert len(allocated["development"]) >= 1800 and len(allocated["confirmation"]) >= 3000, (
        target,
        {k: len(v) for k, v in allocated.items()},
    )
    # Subdivide development by whole groups as well; no question/doc leakage among selectors.
    dev_groups = [ids for ids in ordered if details[str(ids[0])]["split"] == "development"]
    dev_target = {
        "model_dev": 512,
        "router_train": 1024,
        "router_dev": len(allocated["development"]) - 1536,
    }
    sub = {k: [] for k in dev_target}
    for ids in dev_groups:
        part = max(dev_target, key=lambda k: dev_target[k] - len(sub[k]))
        sub[part].extend(ids)
        for i in ids:
            details[str(i)]["role"] = part
    roles = {"train": allocated["train"], "confirmation": allocated["confirmation"], **sub}
    for role, ids in roles.items():
        roles[role] = sorted(
            ids, key=lambda i: hashlib.sha256(f"order-20261126:{i}".encode()).hexdigest()
        )
    audit = {
        role: dict(items=len(ids), groups=len({details[str(i)]["group"] for i in ids}))
        for role, ids in roles.items()
    }
    record = dict(
        time=now(),
        seed_label="journal-20261126",
        algorithm="descending component size, hash tie break, largest remaining target deficit",
        grouping="All 10 original retrieved Wikipedia page titles, subject entity IDs, normalized questions.",
        targets=target,
        roles=roles,
        rows=details,
        audit=audit,
        split_key_intersections=intersections,
        largest_component=len(ordered[0]),
        components=len(groups),
        inputs_sha256=sha(OUT / "data/encoder_inputs.json"),
        corpus_map_sha256=sha(OUT / "corpus/PAGE_MAP.json"),
        confirmation_outcomes_accessed=False,
        pretraining_overlap="unknown",
        distribution_caveat="Grouping changes the population: heavily connected entities/documents fall in training. Report split composition and do not claim a random iid sample of all PopQA.",
    )
    save(OUT / "SPLIT.json", record)
    print(
        json.dumps(
            dict(audit=audit, split_key_intersections=intersections, largest_component=len(ordered[0])),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
