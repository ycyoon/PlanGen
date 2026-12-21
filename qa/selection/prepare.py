from pathlib import Path

"""New question/entity/page-disjoint natural-QA inputs, selected without outcomes."""
import collections
import gc
import hashlib
import pickle
import re
import traceback

from transformers import AutoTokenizer

from qa.core import ASSETS, RUN, identity, now, owned, read, save, sha
from qa.jobs import progress
from qa.popqa.prepare_inputs import normal

OUT = RUN
OLD = RUN / "popqa"
A = RUN / "allocation"


def inputs(role=None):
    rows = read(A / "data/encoder_inputs.json")
    return rows if role is None else [r for r in rows if r["role"] == role]


class Restricted(pickle.Unpickler):
    def find_class(self, module, name):
        return {
            ("collections", "defaultdict"): collections.defaultdict,
            ("builtins", "list"): list,
            ("builtins", "set"): set,
        }[(module, name)]


def clean(text):
    return re.sub(r"\s+", " ", text.replace("<e>", "").replace("</e>", "")).strip()


def main():
    folder = OUT / "allocation/inputs"
    with owned(folder):
        old = read(OLD / "data/encoder_inputs.json")
        prior_entities = {normal(r["subject_title"]) for r in old}
        # Fixed source row indices matching previously seen questions, before filtering by entity.
        overlaps = read(Path(__file__).with_name("excluded_indices.json"))
        expected = {
            "development": "23724d1a22c02092a77ab422350aba06235a49b96fe2c7991a95e43d41a3c61a",
            "confirmation": "aacbd111c4d55024518eef56924497593df59bcf562ef2bc86f66fc7ca582e5e",
        }
        records = []
        excluded = collections.Counter()
        for split in ["development", "confirmation"]:
            path = ASSETS / "raw" / f"{split}.pkl"
            assert sha(path) == expected[split]
            with path.open("rb") as stream:
                raw = Restricted(stream).load()
            for i, row in enumerate(raw):
                question = normal(row["question"])
                entities = {normal(e) for e in row["question_entity"]}
                if i in overlaps[split]:
                    excluded["prior_question"] += 1
                    continue
                if entities & prior_entities:
                    excluded["prior_subject_entity"] += 1
                    continue
                if not entities or not row["answers"] or len(row["ctxs"]) < 10:
                    excluded["missing_metadata"] += 1
                    continue
                passages = [
                    dict(title=clean(c["title"]), text=clean(c["text"]), id=str(c["id"]))
                    for c in row["ctxs"][:10]
                ]
                keys = (
                    {"q:" + question}
                    | {"e:" + e for e in entities}
                    | {"p:" + normal(c["title"]) for c in passages}
                )
                records.append(
                    dict(
                        key=f"entityquestions:{split}:{i}",
                        question=row["question"],
                        aliases=row["answers"],
                        entities=sorted(entities),
                        passages=passages,
                        split=split,
                        group_keys=sorted(keys),
                    )
                )
            del raw
            gc.collect()
            progress(folder, "metadata_only_grouping", source=split, eligible=len(records))
        parent = list(range(len(records)))
        seen = {}

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        for i, row in enumerate(records):
            for key in row["group_keys"]:
                if key in seen:
                    parent[find(i)] = find(seen[key])
                else:
                    seen[key] = i
        groups = collections.defaultdict(list)
        for i in range(len(records)):
            groups[find(i)].append(i)
        distribution = sorted([len(v) for v in groups.values()], reverse=True)
        save(
            folder / "METADATA_AUDIT.json",
            dict(
                time=now(),
                eligible=len(records),
                excluded=dict(excluded),
                groups=len(groups),
                largest_components=distribution[:30],
                confirmation_model_outcomes=False,
                grouping="Normalized question, linked question entity, and all top-ten retrieved Wikipedia titles. Old questions and PopQA subject entities excluded. Some historical context pages may recur; report this separately.",
            ),
        )
        # Large connected components belong to development; held-out rows come only
        # from other components. This is an explicitly conditional population.
        ordered = sorted(
            groups.values(),
            key=lambda ids: hashlib.sha256(
                ("arr-allocation-112828:" + min(records[i]["key"] for i in ids)).encode()
            ).hexdigest(),
        )
        targets = {
            "router_train": 1200,
            "router_tune": 600,
            "router_calibration": 600,
            "confirmation": 4000,
        }
        selected = {k: [] for k in targets}
        details = {}
        role_keys = {k: set() for k in targets}
        for ids in ordered:
            if len(ids) > 128:
                continue
            by_split = {
                s: [i for i in ids if records[i]["split"] == s] for s in ["development", "confirmation"]
            }
            possible = [
                k
                for k in targets
                if len(selected[k]) < targets[k]
                and by_split["confirmation" if k == "confirmation" else "development"]
            ]
            if not possible:
                continue
            role = max(possible, key=lambda k: (targets[k] - len(selected[k])) / targets[k])
            candidates = sorted(
                by_split["confirmation" if role == "confirmation" else "development"],
                key=lambda i: hashlib.sha256(records[i]["key"].encode()).hexdigest(),
            )
            chosen = candidates[: min(4, targets[role] - len(selected[role]))]
            group = hashlib.sha256("|".join(sorted(records[i]["key"] for i in ids)).encode()).hexdigest()
            selected[role].extend(chosen)
            for i in chosen:
                details[i] = dict(role=role, group=group)
            role_keys[role].update(key for i in ids for key in records[i]["group_keys"])
        assert all(len(selected[k]) == v for k, v in targets.items()), (
            "Insufficient disjoint metadata cohort",
            {k: len(v) for k, v in selected.items()},
        )
        assert all(not role_keys[a] & role_keys[b] for a in targets for b in targets if a < b)
        tokenizer = AutoTokenizer.from_pretrained(
            str(ASSETS / "models/mistral-7b-instruct-v0.2"), use_fast=False, local_files_only=True
        )
        output = []
        roles = {k: [] for k in targets}
        for role, indices in selected.items():
            for i in indices:
                r = records[i]
                text = "\n\n".join(c["title"] + " " + c["text"] for c in r["passages"])
                ids = tokenizer(
                    text, add_special_tokens=True, truncation=True, max_length=1024
                ).input_ids
                assert 512 < len(ids) <= 1024, (
                    "Unexpected context length before fitting",
                    r["key"],
                    len(ids),
                )
                aliases = r["aliases"]
                assert isinstance(aliases, list) and all(isinstance(a, str) and a for a in aliases)
                index = len(output)
                roles[role].append(index)
                output.append(
                    dict(
                        index=index,
                        key=r["key"],
                        question=r["question"],
                        aliases=aliases,
                        canonical=aliases[0],
                        context=text,
                        context_ids=ids,
                        context_tokens=len(ids),
                        group=details[i]["group"],
                        role=role,
                        entities=r["entities"],
                        titles=[c["title"] for c in r["passages"]],
                        popularity=0,
                    )
                )
        save(OUT / "allocation/data/encoder_inputs.json", output)
        save(OUT / "allocation/data/ROLES.json", roles)
        rows = inputs()
        donors = {}
        for role in ["router_train", "router_tune", "router_calibration"]:
            group = [r for r in rows if r["role"] == role]
            ordered = sorted(
                group, key=lambda r: hashlib.sha256(("donor-112828:" + r["key"]).encode()).hexdigest()
            )
            for i, row in enumerate(ordered):
                aliases = {normal(a) for a in row["aliases"]}
                for offset in range(1, len(ordered)):
                    donor = ordered[(i + offset) % len(ordered)]
                    if donor["group"] == row["group"]:
                        continue
                    if aliases & {normal(a) for a in donor["aliases"]}:
                        continue
                    text = normal(donor["context"])
                    if any(a and a in text for a in aliases):
                        continue
                    donors[str(row["index"])] = donor["index"]
                    break
                assert str(row["index"]) in donors
        save(A / "data/DONORS.json", donors)
        save(
            folder / "COMPLETED.json",
            dict(
                time=now(),
                status="fresh_cohort_frozen_without_model_outputs",
                counts={k: len(v) for k, v in roles.items()},
                files={
                    str(OUT / "allocation/data" / n): sha(OUT / "allocation/data" / n)
                    for n in ["encoder_inputs.json", "ROLES.json"]
                },
                metadata_sha256=sha(folder / "METADATA_AUDIT.json"),
                caveat="Components over 128 examples excluded and at most four questions retained per component, before model outcomes. Conditional entity/page-disjoint cohort, not all EntityQuestions. Public/pretraining exposure remains unknown. No KG triples, supporting facts, entity annotations or gold answers enter routing features.",
            ),
        )


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        save(
            OUT / "allocation/inputs/FAILED.json",
            dict(time=now(), error=traceback.format_exc(), **identity()),
        )
        raise
