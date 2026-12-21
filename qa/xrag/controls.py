"""Full released benchmarks, controlled donors and itemwise output accounting."""

import hashlib
import json
import random
import re
import sys
import time
import unicodedata

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from qa.core import VENDOR, now, read, save, sha
from qa.popqa.modeling import OLD_MODELS, NativeQA
from qa.xrag.native import cache_load, panel_for

from .common import OUT, progress

DATASETS = {"triviaqa": 11313, "nq_open": 3610, "webqa": 2032}
MODES = ["closed", "document", "zero", "topic_donor", "unrelated_donor", "shuffled_donor", "nonsense"]


def native():
    sys.path.insert(0, str(VENDOR / "xRAG"))
    import src.eval.run_eval as module
    import src.eval.utils as metrics

    return module, metrics


def prepare(folder):
    from transformers import AutoTokenizer

    _, metrics = native()
    tok = AutoTokenizer.from_pretrained(
        str(OLD_MODELS / "Salesforce--SFR-Embedding-Mistral"), local_files_only=True
    )
    files = {}
    counts = {}
    torch.set_num_threads(8)
    for dataset, n in DATASETS.items():
        panel = panel_for(dataset)
        assert len(panel) == n
        vectors, receipts = cache_load(dataset)
        q = vectors["question"].float()
        d = vectors["document"].float()
        q = q / q.norm(dim=1, keepdim=True)
        d = d / d.norm(dim=1, keepdim=True)
        ids = [
            tok(r["passage"], max_length=180, truncation=True, add_special_tokens=True).input_ids
            for r in panel
        ]
        normalized = [unicodedata.normalize("NFKC", r["passage"]).casefold() for r in panel]
        output = []
        for start in range(0, n, 128):
            similarities = (q[start : start + 128] @ d.T).numpy()
            for offset, sim in enumerate(similarities):
                i = start + offset
                row = panel[i]
                aliases = [a for a in row["aliases"] if a.strip()]
                assert aliases

                def eligible(j):
                    if i == j or row["passage_id"] == panel[j]["passage_id"]:
                        return False
                    if abs(len(ids[i]) - len(ids[j])) > max(4, int(0.1 * len(ids[i]))):
                        return False
                    text = panel[j]["passage"]
                    return not metrics.has_answer(aliases, text) and not any(
                        re.search(
                            r"(?<!\w)"
                            + re.escape(unicodedata.normalize("NFKC", a).casefold())
                            + r"(?!\w)",
                            normalized[j],
                        )
                        for a in aliases
                    )

                order = np.argsort(sim, kind="stable")
                near = next((int(j) for j in order[::-1] if eligible(int(j))), None)
                far = next((int(j) for j in order if eligible(int(j))), None)
                assert near is not None and far is not None, (
                    "No length-matched alias-excluded donor",
                    dataset,
                    i,
                )
                rng = random.Random(
                    int(hashlib.sha256((dataset + ":" + str(row["key"])).encode()).hexdigest()[:16], 16)
                )
                source = ids[near]
                special = set(tok.all_special_ids)
                left = [source[0]] if source[0] in special else []
                right = [source[-1]] if source[-1] in special else []
                body = source[len(left) : len(source) - len(right) if right else None]
                # SentencePiece beginning-of-word groups preserve the exact token multiset/length.
                groups = []
                for token in body:
                    text = tok.convert_ids_to_tokens(token)
                    if not groups or text.startswith("▁"):
                        groups.append([])
                    groups[-1].append(token)
                shuffled = None
                for _ in range(100):
                    rng.shuffle(groups)
                    candidate = left + [t for g in groups for t in g] + right
                    if not metrics.has_answer(aliases, tok.decode(candidate, skip_special_tokens=True)):
                        shuffled = candidate
                        break
                assert shuffled is not None
                assert len(shuffled) == len(source) and sorted(shuffled) == sorted(source)
                nonsense = None
                for _ in range(100):
                    text = " ".join(
                        "".join(rng.choice("bcdfghjklmnpqrstvwxz") for _ in range(7)) for _ in range(180)
                    )
                    raw = tok(text, add_special_tokens=False).input_ids
                    candidate = left + raw[: len(body)] + right
                    if len(candidate) == len(source) and not metrics.has_answer(
                        aliases, tok.decode(candidate, skip_special_tokens=True)
                    ):
                        nonsense = candidate
                        break
                assert nonsense is not None
                output.append(
                    dict(
                        index=i,
                        key=row["key"],
                        topic_donor=near,
                        unrelated_donor=far,
                        topic_similarity=float(sim[near]),
                        unrelated_similarity=float(sim[far]),
                        source_tokens=len(ids[i]),
                        donor_tokens=len(source),
                        shuffled_ids=shuffled,
                        nonsense_ids=nonsense,
                    )
                )
            progress(folder, "donor_metadata", dataset=dataset, completed=len(output), total=n)
        path = folder / (dataset + ".json")
        save(path, output)
        files[str(path)] = sha(path)
        counts[dataset] = dict(questions=n, cache_receipts=receipts)
    save(
        folder / "DEFINITIONS.json",
        dict(
            time=now(),
            counts=counts,
            topic="Nearest SFR question-to-passage cosine among full-text answer-excluded, different-passage, length-matched donors. Semantic-neighbor proxy, not verified same relation.",
            unrelated="Lowest cosine within the same eligible pool; a dissimilarity proxy, not proof of semantic irrelevance.",
            shuffle="Permute SentencePiece word-start groups of the topic donor, preserving all token IDs and input length; retain BOS/EOS positions.",
            nonsense="Deterministic random consonant nonwords, exact same encoder token length as the topic donor, checked against recipient aliases.",
            interpretation="These are controlled descriptive contrasts; equality does not prove pure format, and an ordering alone does not identify semantic causation.",
            public_protocol="First provided passage and released SFR encoder 180-token limit, fixed released xRAG, original prompt, batch1, full released vocabulary, greedy own punctuation/EOS stop and 100-token cap.",
        ),
    )
    files[str(folder / "DEFINITIONS.json")] = sha(folder / "DEFINITIONS.json")
    return dict(files=files, counts=counts)


def metadata(dataset):
    folder = OUT / "jobs/C3_prepare"
    done = read(folder / "COMPLETED.json")
    path = folder / (dataset + ".json")
    assert sha(path) == done["files"][str(path)]
    return read(path)


def encode(folder, config):
    dataset = config["dataset"]
    rows = metadata(dataset)
    selected = rows[config["shard"] :: 4]
    model = NativeQA("xrag")
    values = {m: [] for m in ["shuffled_donor", "nonsense"]}
    index = []
    start = time.monotonic()
    with torch.inference_mode():
        for count, row in enumerate(selected, 1):
            for mode, key in [("shuffled_donor", "shuffled_ids"), ("nonsense", "nonsense_ids")]:
                # Preserve encoder inputs exactly; store preprojector vectors for released model reuse.
                model.encode_token_ids(row[key])
                values[mode].append(model.last_encoder_vector[0])
            index.append(row["index"])
            if count % 16 == 0:
                progress(
                    folder,
                    "encoding_donor_controls",
                    completed=count,
                    total=len(selected),
                    seconds_per_item=(time.monotonic() - start) / count,
                )
    path = folder / "VECTORS.safetensors"
    save_file({m: torch.stack(v).contiguous() for m, v in values.items()}, str(path))
    save(folder / "INDICES.json", index)
    return dict(files={str(p): sha(p) for p in [path, folder / "INDICES.json"]}, questions=len(selected))


def scores(answer, aliases, metrics):
    usable = [a for a in aliases if a.strip()]
    return dict(
        match=float(metrics.has_answer(usable, answer)),
        em=float(metrics.ems(answer, usable)),
        f1=float(metrics.f1(answer, usable)),
    )


@torch.inference_mode()
def generate(model, ids, memory):
    embeds = model.token_embeddings(ids)
    if memory is not None:
        assert ids.count(model.xid) == 1
        embeds = embeds.clone()
        embeds[:, ids.index(model.xid)] = memory.to(embeds)
    out = model.model.model(inputs_embeds=embeds, use_cache=True, return_dict=True)
    tokens = []
    lookbacks = {
        m: len(model.tokenizer.encode(m, add_special_tokens=False)) + 2 for m in ["\n", ".", ","]
    }
    for step in range(100):
        token = int(model.model.lm_head(out.last_hidden_state[:, -1]).float().argmax(-1))
        if token == model.tokenizer.eos_token_id:
            break
        tokens.append(token)
        if any(
            m in model.tokenizer.decode(tokens[-n:], skip_special_tokens=False)
            for m, n in lookbacks.items()
        ):
            break
        if step < 99:
            out = model.model.model(
                input_ids=torch.tensor([[token]], device="cuda"),
                past_key_values=out.past_key_values,
                use_cache=True,
                return_dict=True,
            )
    return tokens


def evaluate(folder, config):
    dataset = config["dataset"]
    meta = metadata(dataset)
    panel = panel_for(dataset)
    vectors, receipts = cache_load(dataset)
    controls = {mode: {} for mode in ["shuffled_donor", "nonsense"]}
    for shard in range(4):
        source = OUT / "jobs" / f"C3_encode_{dataset}_{shard}"
        done = read(source / "COMPLETED.json")
        for p, h in done["files"].items():
            assert sha(p) == h
        indices = read(source / "INDICES.json")
        values = load_file(str(source / "VECTORS.safetensors"))
        for mode in controls:
            controls[mode].update({i: values[mode][j] for j, i in enumerate(indices)})
    module, metrics = native()
    model = NativeQA("xrag", encoder=False)
    selected = list(range(config["shard"], len(panel), 8))
    path = folder / "PREDICTIONS.jsonl"
    start = time.monotonic()
    count = 0
    with path.open("x") as f, torch.inference_mode():
        for i in selected:
            row = panel[i]
            m = meta[i]
            sample = [dict(question=row["question"], background=[row["passage"]])]
            prompts = {}
            for mode in ["closed", "compressed"]:
                prompts[mode] = module.prepare_prompts(
                    None,
                    sample,
                    "open_qa",
                    model.tokenizer,
                    n_shot=0,
                    use_rag=mode != "closed",
                    retrieval_embed_length=int(mode == "compressed"),
                    chat_format=module.create_prompt_with_mistral_chat_format,
                )[0][0]
            for mode in MODES:
                vector = None
                if mode in ["document", "zero"]:
                    vector = vectors["document"][i]
                elif mode in ["topic_donor", "unrelated_donor"]:
                    vector = vectors["document"][m[mode]]
                elif mode in controls:
                    vector = controls[mode][i]
                memory = (
                    None
                    if vector is None
                    else model.model.projector(
                        vector.to(device="cuda", dtype=torch.bfloat16).unsqueeze(0)
                    )
                )
                if mode == "zero":
                    memory = torch.zeros_like(memory)
                ids = model.tokenizer(
                    prompts["closed" if mode == "closed" else "compressed"], add_special_tokens=True
                ).input_ids
                tokens = generate(model, ids, memory)
                answer = model.tokenizer.decode(tokens, skip_special_tokens=True).strip()
                record = dict(
                    dataset=dataset,
                    index=i,
                    key=row["key"],
                    passage_id=row["passage_id"],
                    condition=mode,
                    tokens=tokens,
                    answer=answer,
                    length=len(tokens),
                    score=scores(answer, row["aliases"], metrics),
                    first_k={
                        str(k): scores(
                            model.tokenizer.decode(tokens[:k], skip_special_tokens=True).strip(),
                            row["aliases"],
                            metrics,
                        )
                        for k in [1, 4, 8, 16]
                    },
                    donor_index=m.get(mode),
                    max_new_tokens=100,
                    batch_size=1,
                    stopping="own newline/period/comma/EOS",
                )
                f.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                count += 1
            if count % 56 == 0:
                f.flush()
                progress(
                    folder,
                    "public_benchmark_generation",
                    completed=count,
                    total=len(selected) * len(MODES),
                    seconds_per_prediction=(time.monotonic() - start) / count,
                    remaining_seconds=(time.monotonic() - start)
                    / count
                    * (len(selected) * len(MODES) - count),
                )
    return dict(
        files={str(path): sha(path)}, rows=count, questions=len(selected), cache_receipts=receipts
    )


def run(folder, config):
    return (
        prepare(folder)
        if config["task"] == "prepare"
        else encode(folder, config)
        if config["task"] == "encode"
        else evaluate(folder, config)
    )
