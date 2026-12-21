"""Fixed gold-token likelihood; no generated answer or outcome-based selection."""

import argparse
import json
import os
import time
import traceback

from qa.core import identity, now, owned, read, save, sha

from .common import (
    CONDITIONS,
    DATASETS,
    MODEL,
    OUT,
    SEED,
    SHARDS,
    jobs,
    panel_path,
    verify_sources,
)


def joint_tokens(tok, prompt, answer):
    """Score exactly the continuation after the real prompt, without EOS."""
    prefix = tok(prompt).input_ids
    joint = tok(prompt + " " + answer).input_ids
    if joint[:len(prefix)] != prefix or len(joint) == len(prefix):
        raise ValueError("The prompt must be an unchanged prefix with a nonempty answer.")
    return prefix, joint[len(prefix):]


def answer_losses(model, prompt_ids, answer_ids, vector=None):
    import torch

    device = next(model.parameters()).device
    sequence = torch.tensor([prompt_ids + answer_ids], device=device)
    kwargs = {} if vector is None else {"retrieval_embeds": vector[None].to(device)}
    output = model(
        input_ids=sequence, attention_mask=torch.ones_like(sequence), use_cache=False, **kwargs
    )
    logits = output.logits[0, len(prompt_ids) - 1 : -1].float()
    target = torch.tensor(answer_ids, device=device)
    assert logits.shape[0] == len(answer_ids)
    return torch.nn.functional.cross_entropy(logits, target, reduction="none")


def run(name, preflight=False):
    import torch
    import transformers
    from transformers import AutoTokenizer

    from qa.xrag.native import cache_load, native_module

    assert transformers.__version__ == "4.48.2" and torch.__version__.startswith("2.5.1")
    dest = OUT / ("preflight" if preflight else "jobs/" + name)
    with owned(dest):
        assert not (dest / "FAILED.json").exists(), "Recorded failure requires explicit repair"
        source_hash = verify_sources()
        for path in (panel_path(d) for d in DATASETS):
            assert sha(path) == read(OUT / "INPUTS.json")["files"][str(path)]
        for d in DATASETS:
            path = OUT / "data" / (d + ".json")
            assert sha(path) == read(OUT / "INPUTS.json")["files"][str(path)]
        torch.set_num_threads(2)
        torch.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        native = native_module()
        tok = AutoTokenizer.from_pretrained(
            str(MODEL), local_files_only=True, use_fast=False, add_eos_token=False, padding_side="left"
        )
        if tok.pad_token is None:
            tok.pad_token_id = tok.unk_token_id
        model = (
            native.XMistralForCausalLM.from_pretrained(
                str(MODEL), torch_dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
            )
            .cuda()
            .eval()
        )
        model.requires_grad_(False)
        model.set_xrag_token_id(tok.convert_tokens_to_ids("<xRAG>"))
        selection = (
            [(d, [0, 1]) for d in DATASETS]
            if preflight
            else [
                (
                    jobs()[name]["dataset"],
                    list(range(jobs()[name]["shard"], DATASETS[jobs()[name]["dataset"]], SHARDS)),
                )
            ]
        )
        total = sum(len(indices) for _, indices in selection) * len(CONDITIONS)
        save(
            dest / "CONFIG.json",
            dict(
                time=now(),
                job=name,
                preflight=preflight,
                torch=torch.__version__,
                transformers=transformers.__version__,
                model_dtype=str(model.dtype),
                attention_implementation=model.config._attn_implementation,
                batch_size=1,
                answer_selection="first official alias, stripped; prompt + one space + alias tokenized together",
                eos_scored=False,
                source_sha256=source_hash,
                input_sha256=sha(OUT / "INPUTS.json"),
                device=torch.cuda.get_device_name(),
                cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
            ),
        )
        completed = 0
        start = time.monotonic()
        with torch.inference_mode(), (dest / "answers.jsonl").open("x", buffering=1) as f:
            for dataset, indices in selection:
                panel = read(panel_path(dataset))
                mapping = read(OUT / "data" / (dataset + ".json"))
                vectors, cache_receipts = cache_load(dataset)
                for i in indices:
                    row, mapped = panel[i], mapping[i]
                    assert row["key"] == mapped["key"] and mapped["index"] == i
                    sample = [dict(question=row["question"], background=[row["passage"]])]
                    prompts = {}
                    suffix = {}
                    for compressed in (False, True):
                        pp, _ = native.prepare_prompts(
                            None,
                            sample,
                            "open_qa",
                            tok,
                            n_shot=0,
                            use_rag=compressed,
                            retrieval_embed_length=int(compressed),
                            chat_format=native.create_prompt_with_mistral_chat_format,
                        )
                        prompts[compressed], suffix[compressed] = joint_tokens(
                            tok, pp[0], mapped["canonical_answer"]
                        )
                    assert suffix[False] == suffix[True]
                    answer_ids = suffix[False]
                    assert answer_ids and model.xrag_token_id not in answer_ids
                    for condition in CONDITIONS:
                        donor = i
                        if condition.startswith("old"):
                            donor = mapped["old_donors"][int(condition[-1]) - 1]
                        if condition.startswith("excluded"):
                            donor = mapped["excluded_donors"][int(condition[-1]) - 1]
                        vector = (
                            None
                            if condition == "closed"
                            else vectors["question" if condition == "question" else "document"][donor]
                        )
                        hook = (
                            model.projector.register_forward_hook(
                                lambda m, a, output: torch.zeros_like(output)
                            )
                            if condition == "zero"
                            else None
                        )
                        prompt_ids = prompts[condition != "closed"]
                        try:
                            losses = answer_losses(model, prompt_ids, answer_ids, vector)
                            assert torch.isfinite(losses).all()
                            if preflight:
                                repeated = answer_losses(model, prompt_ids, answer_ids, vector)
                                assert torch.equal(losses, repeated), (
                                    "Nondeterministic",
                                    dataset,
                                    i,
                                    condition,
                                )
                        finally:
                            if hook is not None:
                                hook.remove()
                        rec = dict(
                            dataset=dataset,
                            index=i,
                            key=row["key"],
                            passage_id=row["passage_id"],
                            condition=condition,
                            donor_index=donor if condition.startswith(("old", "excluded")) else None,
                            answer_token_ids=answer_ids,
                            prompt_token_ids=prompt_ids,
                            token_nll=losses.tolist(),
                            mean_nll=float(losses.mean()),
                            sum_nll=float(losses.sum()),
                        )
                        f.write(json.dumps(rec) + "\n")
                        completed += 1
                    save(
                        dest / "progress.json",
                        dict(
                            time=now(),
                            completed=completed,
                            total=total,
                            elapsed_seconds=time.monotonic() - start,
                            seconds_per_row=(time.monotonic() - start) / completed,
                            peak_memory_bytes=torch.cuda.max_memory_allocated(),
                            **identity(),
                        ),
                    )
        assert completed == total
        assert source_hash == verify_sources()
        save(
            dest / "COMPLETED.json",
            dict(
                time=now(),
                status="finished_awaiting_independent_check",
                rows=completed,
                source_sha256=source_hash,
                peak_memory_bytes=torch.cuda.max_memory_allocated(),
                files={n: sha(dest / n) for n in ("answers.jsonl", "CONFIG.json")},
                **identity(),
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--job", default="preflight")
    p.add_argument("--preflight", action="store_true")
    args = p.parse_args()
    try:
        run(args.job, args.preflight)
    except BaseException:
        folder = OUT / ("preflight" if args.preflight else "jobs/" + args.job)
        save(folder / "FAILED.json", dict(time=now(), error=traceback.format_exc(), **identity()))
        raise
