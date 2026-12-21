import json
import time

import torch

from qa.core import identity, model_dir, now, save

CONDITIONS = ("closed", "document", "question", "swap1", "swap2", "swap3")


def groups(count, shard, shards):
    # Preserve the exact contiguous four-item groups used by the upstream CLI.
    return [
        list(range(start, min(start + 4, count)))
        for start in range(0, count, 4)
        if (start // 4) % shards == shard
    ]


@torch.no_grad()
def evaluate(job, dest):
    import transformers

    from .native import cache_load, native_module, panel_for

    native = native_module()
    from src.eval import utils as metrics
    from transformers import AutoTokenizer

    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(6170)
    torch.cuda.manual_seed_all(6170)
    path = model_dir("Hannibal046/xrag-7b")
    tok = AutoTokenizer.from_pretrained(
        str(path), local_files_only=True, use_fast=False, add_eos_token=False, padding_side="left"
    )
    if tok.pad_token is None:
        tok.pad_token_id = tok.unk_token_id if tok.unk_token_id is not None else tok.eos_token_id
    native.tokenizer = tok
    model = native.XMistralForCausalLM.from_pretrained(
        str(path), torch_dtype=torch.bfloat16, device_map="auto", local_files_only=True
    ).eval()
    model.requires_grad_(False)
    model.set_xrag_token_id(tok.convert_tokens_to_ids("<xRAG>"))
    panel = panel_for("triviaqa")
    vectors, receipts = cache_load("triviaqa")
    batches = groups(len(panel), job["shard"], job["shards"])
    save(
        dest / "CONFIG.json",
        dict(
            time=now(),
            job=job,
            torch=torch.__version__,
            transformers=transformers.__version__,
            dtype=str(model.dtype),
            attention_implementation=model.config._attn_implementation,
            model_config=model.config.to_dict(),
            generation_config=model.generation_config.to_dict(),
            tokenizer_class=type(tok).__name__,
            tokenizer_special_tokens=tok.special_tokens_map,
            batch_size=4,
            groups=batches,
            cache_receipts=receipts,
            scope="Batch-four sensitivity with identical preserved SFR vectors; no encoder rerun or encoder-runtime equivalence claim. Original native prompt/generation functions unchanged.",
        ),
    )
    begin = time.monotonic()
    completed = 0
    with (dest / "answers.jsonl").open("x", buffering=1) as stream:
        for batch in batches:
            samples = [
                dict(question=panel[i]["question"], background=[panel[i]["passage"]]) for i in batch
            ]
            formats = {}
            for use in (False, True):
                prompts, _ = native.prepare_prompts(
                    None,
                    samples,
                    "open_qa",
                    tok,
                    n_shot=0,
                    use_rag=use,
                    retrieval_embed_length=int(use),
                    chat_format=native.create_prompt_with_mistral_chat_format,
                )
                formats[use] = (prompts, tok(prompts, padding="longest", return_tensors="pt"))
            for condition in CONDITIONS:
                prompts, padded = formats[condition != "closed"]
                donors = [
                    panel[i]["donors"][int(condition[-1]) - 1]
                    if condition.startswith("swap")
                    else i
                    for i in batch
                ]
                arm = "question" if condition == "question" else "document"
                embeds = None if condition == "closed" else [[vectors[arm][i]] for i in donors]
                answers = native.llm_for_open_generation(
                    model, tok, prompts, embeds, batch_size=4, enable_progress_bar=False
                )
                assert len(answers) == len(batch)
                for pos, (i, donor, answer) in enumerate(zip(batch, donors, answers)):
                    row = panel[i]
                    ids = tok(answer, add_special_tokens=False).input_ids
                    record = dict(
                        index=i,
                        key=row["key"],
                        passage_id=row["passage_id"],
                        condition=condition,
                        runtime=transformers.__version__,
                        batch_size=4,
                        batch_indices=batch,
                        aliases=row["aliases"],
                        answer=answer,
                        prompt=prompts[pos],
                        prompt_token_ids=tok(prompts[pos]).input_ids,
                        padded_prompt_token_ids=padded.input_ids[pos].tolist(),
                        prompt_attention_mask=padded.attention_mask[pos].tolist(),
                        donor_index=donor if condition.startswith("swap") else None,
                        donor_key=panel[donor]["key"] if condition.startswith("swap") else None,
                        retokenized_answer_ids=ids,
                        generated_token_count=len(ids),
                        match=100 * float(metrics.has_answer(row["aliases"], answer)),
                        em=100 * float(metrics.ems(answer, row["aliases"])),
                        f1=100 * float(metrics.f1(answer, row["aliases"])),
                    )
                    stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                    completed += 1
                save(
                    dest / "progress.json",
                    dict(
                        time=now(),
                        completed=completed,
                        total=sum(map(len, batches)) * 5,
                        elapsed_seconds=time.monotonic() - begin,
                        seconds_per_answer=(time.monotonic() - begin) / completed,
                        **identity(),
                    ),
                )
    save(
        dest / "RESULT.json",
        dict(
            time=now(),
            files=["answers.jsonl", "CONFIG.json"],
            rows=completed,
            questions=sum(map(len, batches)),
            whole_original_batch_groups=True,
        ),
    )
