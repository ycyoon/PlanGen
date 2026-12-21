"""Independent cache checks and training-only constants; no held-out QA scores."""

import random
import traceback

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from qa.core import ASSETS, identity, now, owned, read, save, sha

from .dataset import OUT, CacheBank, Data
from .map_corpus import digest
from .prepare_inputs import normal


def main():
    folder = OUT / "controls"
    if (folder / "COMPLETED.json").exists():
        return
    with owned(folder):
        torch.set_num_threads(4)
        data = Data()
        roles = data.split["roles"]
        assert data.split["inputs_sha256"] == sha(OUT / "data/encoder_inputs.json")
        assert data.split["corpus_map_sha256"] == sha(OUT / "corpus/PAGE_MAP.json")
        raw = read(ASSETS / "raw/popqa.json")
        mapping = read(OUT / "corpus/PAGE_MAP.json")
        split_keys = {}
        counts = {}
        file_hashes = {}
        for role, indices in roles.items():
            keys = set()
            for i in indices:
                row = data.rows[i]
                keys.update(["e:" + row["entity"], "q:" + normal(row["question"])])
                for passage in raw[i]["passages"][:10]:
                    keys.update("p:" + normal(m["title"]) for m in mapping[digest(passage)])
            for other, previous in split_keys.items():
                assert not keys & previous, (role, other)
            split_keys[role] = keys
            counts[role] = len(indices)
        for architecture in ["xrag", "icae"]:
            seen = set()
            for shard in range(4):
                part = OUT / "cache" / f"{architecture}_{shard}"
                done = read(part / "COMPLETED.json")
                assert done["index_sha256"] == sha(part / "INDEX.json")
                for chunk in read(part / "INDEX.json"):
                    assert sha(chunk["path"]) == chunk["sha256"]
                    file_hashes[chunk["path"]] = chunk["sha256"]
                    with safe_open(chunk["path"], framework="pt", device="cpu") as handle:
                        tensors = {k: handle.get_tensor(k) for k in handle.keys()}
                        for value in tensors.values():
                            assert torch.isfinite(value).all()
                        assert tensors["document"].shape == (
                            len(chunk["items"]),
                            1 if architecture == "xrag" else 256,
                            4096,
                        )
                        for item in chunk["items"]:
                            i = item["index"]
                            assert i not in seen
                            seen.add(i)
                            assert item["base_context_ids_sha256"] == data.rows[i]["visible_ids_sha256"]
            assert seen == set(data.rows)
        # Each candidate donor is from the SAME role, with a different entity/question,
        # and no released target alias anywhere in the original donor text.
        donors = {}
        excluded = []
        eligible = {role: [] for role in roles}
        normalized = {i: " " + normal(r["context"]) + " " for i, r in data.rows.items()}
        for role, indices in roles.items():
            for i in indices:
                row = data.rows[i]
                aliases = {" " + normal(a) + " " for a in row["aliases"] if normal(a)}
                rng = random.Random(112626000 + i)
                pool = list(indices)
                rng.shuffle(pool)
                chosen = []
                for j in pool:
                    other = data.rows[j]
                    if (
                        i == j
                        or row["entity"] == other["entity"]
                        or normal(row["question"]) == normal(other["question"])
                    ):
                        continue
                    if any(a in normalized[j] for a in aliases):
                        continue
                    chosen.append(j)
                    if len(chosen) == 32:
                        break
                if len(chosen) == 32:
                    donors[str(i)] = chosen
                    eligible[role].append(i)
                else:
                    excluded.append(
                        dict(
                            index=i,
                            role=role,
                            available_donors=len(chosen),
                            aliases=row["aliases"],
                            reason="Fewer than 32 released-alias-excluded same-partition donors",
                        )
                    )
            save(
                folder / "progress.json",
                dict(
                    time=now(),
                    phase="donor_feasibility",
                    role=role,
                    eligible=len(eligible[role]),
                    excluded=len(excluded),
                ),
            )
        minimum = {
            "train": 5000,
            "model_dev": 256,
            "router_train": 600,
            "router_dev": 300,
            "confirmation": 2000,
        }
        assert all(len(eligible[k]) >= minimum[k] for k in minimum), {
            k: len(v) for k, v in eligible.items()
        }
        save(
            folder / "ELIGIBLE_ROLES.json",
            dict(
                time=now(),
                roles=eligible,
                excluded=excluded,
                rule="Before any PopQA QA outcomes, exclude infeasible donor recipients identically in every arm and evaluation. Donor texts remain drawn from the original same-role partition; no supervised example or constant mean uses excluded recipients.",
                original_split_sha256=sha(OUT / "SPLIT.json"),
            ),
        )
        for architecture in ["xrag", "icae"]:
            bank = CacheBank(architecture)
            mean = torch.zeros_like(bank.get(eligible["train"][0]), dtype=torch.float64)
            for i in eligible["train"]:
                mean += bank.get(i).double()
            mean = (mean / len(eligible["train"])).to(torch.bfloat16)
            save_file(
                {"constant": mean.contiguous()}, str(folder / (architecture + "_constant.safetensors"))
            )
            del bank
        save(folder / "DONORS.json", donors)
        save(
            folder / "CHECK.json",
            dict(
                time=now(),
                role_counts=counts,
                all_role_key_intersections_zero=True,
                cache_hashes=file_hashes,
                donor_rule="32 same-role, different-entity/question, released-alias-excluded; canonical donor uses first candidate",
                constant_source="training documents only, float64 accumulation, stored bfloat16",
                split_sha256=sha(OUT / "SPLIT.json"),
                inputs_sha256=sha(OUT / "data/encoder_inputs.json"),
            ),
        )
        save(
            folder / "COMPLETED.json",
            dict(
                time=now(),
                status="independent_input_and_cache_checks_passed",
                artifacts={
                    p.name: sha(p)
                    for p in folder.iterdir()
                    if p.name
                    in [
                        "CHECK.json",
                        "DONORS.json",
                        "ELIGIBLE_ROLES.json",
                        "xrag_constant.safetensors",
                        "icae_constant.safetensors",
                    ]
                },
                **identity(),
            ),
        )


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        save(OUT / "controls/FAILED.json", dict(time=now(), error=traceback.format_exc(), **identity()))
        raise
