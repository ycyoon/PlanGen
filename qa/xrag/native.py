"""Frozen eight-condition short-prompt and two-dataset native evaluations."""

import hashlib
import json
import sys
import time

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from qa.core import VENDOR, identity, model_dir, now, read, save, sha

from .common import OUT

CONDITIONS = ("closed", "full", "document", "question", "zero", "swap1", "swap2", "swap3")
SHORT_INSTRUCTION = (
    "Answer with only the shortest correct answer. Do not explain or repeat the question."
)


def native_module():
    sys.path.insert(0, str(VENDOR / "xRAG"))
    import src.eval.run_eval as native

    return native


def panel_for(dataset):
    path = OUT / "data" / f"{dataset}.json"
    return read(path)


def digest(ids):
    return hashlib.sha256(np.asarray(ids, dtype=np.int64).tobytes()).hexdigest()


def adjust_prompt(prompt, style):
    assert style in ("original", "short")
    if style == "original":
        return prompt
    marker = " [/INST]"
    assert prompt.count(marker) == 1
    return prompt.replace(marker, "\n\n" + SHORT_INSTRUCTION + marker)


def update(dest, **kwargs):
    save(dest / "progress.json", dict(time=now(), **identity(), **kwargs))


@torch.no_grad()
def encode(job, dest):
    from transformers import AutoTokenizer

    native = native_module()
    path = model_dir("Salesforce/SFR-Embedding-Mistral")
    tok = AutoTokenizer.from_pretrained(str(path), local_files_only=True)
    model = (
        native.SFR.from_pretrained(
            str(path), torch_dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
        )
        .cuda()
        .eval()
    )
    model.requires_grad_(False)
    panel = panel_for(job["dataset"])
    selected = list(range(job["shard"], len(panel), job["shards"]))
    vectors = {}
    index = {}
    count = 0
    begin = time.monotonic()
    for arm, key in [("document", "passage"), ("question", "question")]:
        values = []
        records = []
        for i in selected:
            row = panel[i]
            ids = tok(row[key], max_length=180, truncation=True, add_special_tokens=True).input_ids
            x = torch.tensor([ids], device="cuda")
            value = native.get_retrieval_embeds(
                model=model, input_ids=x, attention_mask=torch.ones_like(x)
            )
            assert value.shape == (1, 4096) and torch.isfinite(value).all()
            if count == 0:
                reference = native.prepare_retrieval_embeds([row[key]], model, tok, batch_size=1)[0]
                assert torch.equal(value[0].cpu(), reference)
            values.append(value[0].cpu())
            records.append(
                dict(
                    index=i,
                    key=row["key"],
                    visible_ids_sha256=digest(ids),
                    text_sha256=hashlib.sha256(row[key].encode()).hexdigest(),
                )
            )
            count += 1
            update(
                dest,
                phase="encoding",
                arm=arm,
                completed=count,
                total=2 * len(selected),
                elapsed_seconds=time.monotonic() - begin,
            )
        vectors[arm] = torch.stack(values)
        index[arm] = records
    save_file(vectors, str(dest / "encoder.safetensors"))
    save(dest / "INDEX.json", index)
    save(
        dest / "RESULT.json",
        dict(
            time=now(),
            files=["encoder.safetensors", "INDEX.json"],
            embeddings=count,
            upstream_single_embedding_exact=True,
        ),
    )


def cache_load(dataset):
    panel = panel_for(dataset)
    arrays = {a: torch.empty((len(panel), 4096), dtype=torch.bfloat16) for a in ("document", "question")}
    seen = {a: set() for a in arrays}
    receipts = {}
    for name, job in read(OUT / "JOBS.json").items():
        if job["stage"] != "cache" or job["dataset"] != dataset:
            continue
        d = OUT / "jobs" / name
        r = read(d / "COMPLETED.json")
        v = load_file(str(d / "encoder.safetensors"))
        indices = read(d / "INDEX.json")
        for f in ("encoder.safetensors", "INDEX.json"):
            assert sha(d / f) == r["files"][f]
        receipts[name] = sha(d / "COMPLETED.json")
        for arm in arrays:
            for j, row in enumerate(indices[arm]):
                i = row["index"]
                assert i not in seen[arm] and row["key"] == panel[i]["key"]
                arrays[arm][i] = v[arm][j]
                seen[arm].add(i)
    assert all(len(s) == len(panel) for s in seen.values())
    return arrays, receipts


@torch.no_grad()
def evaluate(job, dest):
    from transformers import AutoTokenizer

    native = native_module()
    import src.eval.utils as metrics

    path = model_dir("Hannibal046/xrag-7b")
    tok = AutoTokenizer.from_pretrained(
        str(path), local_files_only=True, use_fast=False, add_eos_token=False, padding_side="left"
    )
    if tok.pad_token is None:
        tok.pad_token_id = tok.unk_token_id if tok.unk_token_id is not None else tok.eos_token_id
    native.tokenizer = tok
    model = (
        native.XMistralForCausalLM.from_pretrained(
            str(path), torch_dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
        )
        .cuda()
        .eval()
    )
    model.requires_grad_(False)
    model.set_xrag_token_id(tok.convert_tokens_to_ids("<xRAG>"))
    panel = panel_for(job["dataset"])
    vectors, receipts = cache_load(job["dataset"])
    selected = list(range(job["shard"], len(panel), job["shards"]))
    samples = [dict(question=panel[i]["question"], background=[panel[i]["passage"]]) for i in selected]
    prompts = {}
    for mode in ("closed", "full", "compressed"):
        originals, _ = native.prepare_prompts(
            None,
            samples,
            "open_qa",
            tok,
            n_shot=0,
            use_rag=mode != "closed",
            retrieval_embed_length=int(mode == "compressed"),
            chat_format=native.create_prompt_with_mistral_chat_format,
        )
        prompts[mode] = [adjust_prompt(p, job["prompt"]) for p in originals]
    save(
        dest / "CONFIG.json",
        dict(
            time=now(),
            job=job,
            model_config=model.config.to_dict(),
            generation_config=model.generation_config.to_dict(),
            tokenizer_class=type(tok).__name__,
            dtype=str(model.dtype),
            attention_implementation=model.config._attn_implementation,
            torch=torch.__version__,
            batch_size=1,
            max_new_tokens=100,
            do_sample=False,
            stop_sequences=["\n", ".", ","],
            short_instruction=SHORT_INSTRUCTION if job["prompt"] == "short" else None,
            cache_receipts=receipts,
        ),
    )
    conditions = CONDITIONS
    if job["dataset"] == "triviaqa":
        noise = {}
        for j in range(4):
            folder = OUT / "jobs" / f"C3_encode_triviaqa_{j}"
            for file, h in read(folder / "COMPLETED.json")["files"].items():
                assert sha(file) == h
            mat = load_file(str(folder / "VECTORS.safetensors"))["nonsense"]
            for i, v in zip(read(folder / "INDICES.json"), mat, strict=True):
                assert i not in noise and v.numel() == 4096
                noise[i] = v
        assert len(noise) == len(panel)
        conditions = (*conditions, "nonsense")
    begin = time.monotonic()
    completed = 0
    with (dest / "answers.jsonl").open("x", buffering=1) as f:
        for pos, i in enumerate(selected):
            row = panel[i]
            for condition in conditions:
                mode = condition if condition in ("closed", "full") else "compressed"
                donor = i
                arm = "question" if condition == "question" else "document"
                if condition.startswith("swap"):
                    donor = row["donors"][int(condition[-1]) - 1]
                v = None if mode != "compressed" else [[vectors[arm][donor]]]
                if condition == "nonsense":
                    v = [[noise[i]]]
                hook = (
                    model.projector.register_forward_hook(lambda m, a, o: torch.zeros_like(o))
                    if condition == "zero"
                    else None
                )
                try:
                    answer = native.llm_for_open_generation(
                        model, tok, [prompts[mode][pos]], v, batch_size=1, enable_progress_bar=False
                    )[0]
                    if pos == 0:
                        again = native.llm_for_open_generation(
                            model, tok, [prompts[mode][pos]], v, batch_size=1, enable_progress_bar=False
                        )[0]
                        assert again == answer, ("Non-deterministic first item", condition)
                finally:
                    if hook is not None:
                        hook.remove()
                record = dict(
                    dataset=job["dataset"],
                    prompt_style=job["prompt"],
                    index=i,
                    key=row["key"],
                    passage_id=row["passage_id"],
                    condition=condition,
                    answer=answer,
                    aliases=row["aliases"],
                    donor_index=donor if condition.startswith("swap") else None,
                    donor_key=panel[donor]["key"] if condition.startswith("swap") else None,
                    prompt=prompts[mode][pos],
                    prompt_ids_sha256=digest(tok(prompts[mode][pos]).input_ids),
                    retokenized_answer_ids=tok(answer, add_special_tokens=False).input_ids,
                    generated_token_count=len(tok(answer, add_special_tokens=False).input_ids),
                    match=100 * float(metrics.has_answer(row["aliases"], answer)),
                    em=100 * float(metrics.ems(answer, row["aliases"])),
                    f1=100 * float(metrics.f1(answer, row["aliases"])),
                )
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                completed += 1
                update(
                    dest,
                    phase="generation",
                    completed=completed,
                    total=len(selected) * len(conditions),
                    condition=condition,
                    elapsed_seconds=time.monotonic() - begin,
                    seconds_per_answer=(time.monotonic() - begin) / completed,
                )
    save(
        dest / "RESULT.json",
        dict(
            time=now(),
            files=["answers.jsonl", "CONFIG.json"],
            rows=completed,
            questions=len(selected),
            deterministic_on_first_item=True,
        ),
    )
