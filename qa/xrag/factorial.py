"""Pair two prompts and three stopping rules on a fixed 512-row sample per dataset."""
import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import os
from pathlib import Path
import socket
import time

import torch
from safetensors.torch import load_file, save_file
from transformers import AutoTokenizer

from qa.core import RUN, lines, model_dir, now, read, save, sha
from qa.xrag.controls import native, metadata
from qa.xrag.native import adjust_prompt, cache_load, panel_for
from qa.xrag.scoring import scores

DATASETS = ("triviaqa", "nq_open", "webqa")
MODES = ("closed", "document", "zero", "topic_donor", "nonsense")
STYLES = ("original", "short")
RULES = ("punctuation", "eos", "batch4")


def sample(dataset, panel):
    def key(i):
        return hashlib.sha256(f"stop-v42|{dataset}|{panel[i]['key']}".encode()).digest()
    return sorted(sorted(range(len(panel)), key=key)[:512])


def stage(base):
    out = base / "inputs"
    out.mkdir(parents=True, exist_ok=True)
    for ds in DATASETS:
        panel = panel_for(ds)
        meta = metadata(ds)
        ids = sample(ds, panel)
        assert len(ids) == 512
        cache, _ = cache_load(ds)
        ns = {}
        for j in range(4):
            folder = RUN / "xrag/jobs" / f"C3_encode_{ds}_{j}"
            files = read(folder / "COMPLETED.json")["files"]
            for f in ("INDICES.json", "VECTORS.safetensors"):
                assert sha(folder / f) == files[str(folder / f)]
            values = load_file(str(folder / "VECTORS.safetensors"))["nonsense"]
            ns.update(zip(read(folder / "INDICES.json"), values, strict=True))
        rows = [dict(index=i, topic_donor=meta[i]["topic_donor"],
                     **{k: panel[i][k] for k in ("key", "aliases", "question", "passage", "passage_id")}) for i in ids]
        save(out / (ds + ".json"), rows)
        save_file(dict(nonsense=torch.stack([ns[i] for i in ids]),
                       document=cache["document"][ids],
                       topic_donor=cache["document"][[r["topic_donor"] for r in rows]]),
                  str(out / (ds + ".safetensors")))


def model_and_prompts(rows):
    native_eval, _ = native()
    path = str(model_dir("Hannibal046/xrag-7b"))
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True, use_fast=False,
                                        padding_side="left", add_eos_token=False)
    if tok.pad_token is None:
        tok.pad_token_id = tok.unk_token_id
    native_eval.tokenizer = tok
    model = native_eval.XMistralForCausalLM.from_pretrained(
        path, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
    ).cuda().eval().requires_grad_(False)
    model.set_xrag_token_id(tok.convert_tokens_to_ids("<xRAG>"))
    prompts = {}
    samples = [dict(question=r["question"], background=[r["passage"]]) for r in rows]
    for use in (False, True):
        base, _ = native_eval.prepare_prompts(
            None, samples, "open_qa", tok, n_shot=0, use_rag=use, retrieval_embed_length=int(use),
            chat_format=native_eval.create_prompt_with_mistral_chat_format)
        for style in STYLES:
            prompts[use, style] = [adjust_prompt(t, style) for t in base]
    return native_eval, tok, model, prompts


def prefix(tokens, tok, stops):
    # The upstream criterion only inspects output IDs, never the question.
    for i in range(1, len(tokens)+1):
        if any(s in tok.decode(tokens[max(0, i-n):i], skip_special_tokens=False) for s, n in stops):
            return tokens[:i]
    return tokens


def scored(tok, ids, aliases):
    if tok.eos_token_id in ids:
        cut = ids.index(tok.eos_token_id)
        assert all(x == tok.pad_token_id for x in ids[cut+1:])
        ids = ids[:cut]
    text = tok.decode(ids, skip_special_tokens=False).strip()
    first = tok.decode(ids[:8], skip_special_tokens=False).strip()
    return dict(text=text, length=len(ids), **scores(text, aliases), first8=scores(first, aliases))


def decode_group(bundle, vectors, rows, indices, mode, style, validate):
    native_eval, tok, model, prompts = bundle
    texts = [prompts[mode != "closed",style][i] for i in indices]
    embeds = None if mode == "closed" else vectors["document" if mode == "zero" else mode][indices]
    hook = model.projector.register_forward_hook(lambda m, a, o:torch.zeros_like(o)) if mode == "zero" else None
    def decode(ids, shared):
        x = tok([texts[i] for i in ids], padding="longest",return_tensors="pt").to("cuda")
        start = x.input_ids.shape[1] if embeds is None else 0
        extra = {} if embeds is None else dict(retrieval_embeds=embeds[ids].cuda())
        if shared:
            extra["stopping_criteria"] = native_eval.stop_sequences_criteria(tok, start, len(ids))
        out = model.generate(input_ids=x.input_ids, attention_mask=x.attention_mask, do_sample=False,
                             use_cache=True, pad_token_id=tok.pad_token_id, max_new_tokens=100, **extra)
        return out[:,start:].tolist()
    try:
        stops = [(s, len(tok.encode(s,add_special_tokens=False))+2) for s in ("\n",".",",")]
        batch = decode([0,1,2,3],True)
        if validate:
            ref = native_eval.llm_for_open_generation(model,tok,texts,None if embeds is None else [[v] for v in embeds],
                                                       batch_size=4,enable_progress_bar=False)
            assert ref == [tok.decode(v,skip_special_tokens=False).strip() for v in batch]
        records = []
        for j,i in enumerate(indices):
            single = decode([j],False)[0]
            early = prefix(single,tok,stops)
            if validate and j==0:
                assert early == decode([j],True)[0]
            rec = dict(key=rows[i]["key"], index=rows[i]["index"], mode=mode,style=style,
                       singleton_ids=single, batch_ids=batch[j], stop_at=len(early))
            for rule, ids in zip(RULES, (early,single,batch[j])):
                rec[rule] = scored(tok,ids,rows[i]["aliases"])
            records.append(rec)
        return records
    finally:
        if hook is not None:
            hook.remove()


@contextmanager
def lease(path):
    with path.open("a") as handle:
        try:
            fcntl.flock(handle,fcntl.LOCK_NB|fcntl.LOCK_EX)
        except BlockingIOError:
            yield False
        else:
            yield True


@torch.no_grad()
def run(base):
    torch.set_num_threads(2)
    torch.manual_seed(6170)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    rows, tensors = [], []
    for ds in DATASETS:
        rows.extend(read(base/"inputs"/(ds+".json")))
        tensors.append(load_file(str(base/"inputs"/(ds+".safetensors"))))
    vectors = {name:torch.cat([t[name] for t in tensors]) for name in tensors[0]}
    assert len(rows) == 1536 and all(v.shape==(1536,4096) for v in vectors.values())
    manifest = {p.name:sha(p) for p in sorted((base/"inputs").glob("*")) if p.is_file()}
    meta = dict(pid=os.getpid(),host=socket.gethostname(),device=os.getenv("CUDA_VISIBLE_DEVICES"),
                torch=torch.__version__,gpu=torch.cuda.get_device_name(),code=sha(Path(__file__)))
    bundle = None
    for start in range(0,512,32):
        for pos,ds in enumerate(DATASETS):
            folder=base/"blocks"/f"{ds}_{start:03d}"
            folder.mkdir(exist_ok=True,parents=True)
            with lease(folder/"lease") as taken:
                if not taken or (folder/"FAILED.json").exists():
                    continue
                path=folder/"groups.jsonl"
                completed=folder/"COMPLETED.json"
                if completed.exists():
                    info=read(completed)
                    assert info["inputs"]==manifest and info["code"]==meta["code"] and info["sha"]==sha(path)
                    continue
                def tick(phase,n):
                    save(folder/"progress.json",dict(**meta,phase=phase,groups=n,total=80,time=now()))
                try:
                    tick("load",0)
                    if bundle is None:
                        bundle=model_and_prompts(rows)
                    todo=[(i,m,s) for i in range(start,start+32,4) for m in MODES for s in STYLES]
                    prior=list(lines(path)) if path.exists() else []
                    assert [(v["i"],v["mode"],v["style"]) for v in prior] == todo[:len(prior)]
                    assert all(v["code"]==meta["code"] and len(v["rows"])==4 for v in prior)
                    with path.open("a", buffering=1) as stream:
                        for t in range(len(prior),len(todo)):
                            i,mode,style=todo[t]
                            ix=list(range(pos*512+i,pos*512+i+4))
                            records=decode_group(bundle,vectors,rows,ix,mode,style,i==0)
                            import json
                            stream.write(json.dumps(dict(code=meta["code"],i=i,mode=mode,style=style,rows=records))+"\n")
                            tick("generate",t+1)
                    assert sum(1 for _ in lines(path))==80
                    save(completed,dict(**meta,inputs=manifest,time=now(),sha=sha(path),groups=80))
                    tick("complete",80)
                except Exception:
                    import traceback
                    save(folder/"FAILED.json",dict(**meta,time=now(),reason=traceback.format_exc()))
                    raise


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("step",choices=["stage","run"])
    ap.add_argument("--base",type=Path,default=RUN/"stopping")
    args=ap.parse_args()
    (stage if args.step=="stage" else run)(args.base)
