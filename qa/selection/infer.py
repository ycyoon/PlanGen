"""Compute question-only scores before reader adaptation, with individual stopping."""

import argparse
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import torch
import transformers
from torch.nn import functional as F

from qa.core import lines, now, owned, save, sha
from qa.popqa.metrics import primary_score
from qa.popqa.reader import Reader


@torch.no_grad()
def greedy(reader, questions):
    embeds = torch.cat([reader.prompt_embeddings(q) for q in questions], dim=0)
    n = len(questions)
    eos = reader.tokenizer.eos_token_id
    done = torch.zeros(n, device="cuda", dtype=torch.bool)
    generated = []
    with reader.decoder_context():
        out = reader.model.model(inputs_embeds=embeds, use_cache=True, return_dict=True)
        for j in range(64):
            logits = F.linear(out.last_hidden_state[:, -1], reader.model.lm_head.weight[:32000])
            next_id = logits.float().argmax(-1)
            done |= next_id.eq(eos)
            generated.append(next_id)
            if j == 63 or bool(done.all()):
                break
            out = reader.model.model(
                input_ids=next_id[:, None],
                past_key_values=out.past_key_values,
                use_cache=True,
                return_dict=True,
            )
    tokens = torch.stack(generated, dim=1).tolist()
    return [t[: t.index(eos)] if eos in t else t for t in tokens]


def execute(source, folder, arch, shard, shards, batch_size):
    with owned(folder):
        assert 0 <= shard < shards and batch_size >= 1
        if (folder / "COMPLETED.json").exists():
            raise FileExistsError(folder)
        rows = list(lines(source))[shard::shards]
        start = time.monotonic()

        def progress(phase, n):
            save(
                folder / "progress.json",
                dict(
                    phase=phase,
                    pid=os.getpid(),
                    time=now(),
                    completed=n,
                    total=len(rows),
                    elapsed=time.monotonic() - start,
                ),
            )

        progress("load", 0)
        torch.manual_seed(112600)
        torch.set_num_threads(2)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        reader = Reader(arch, arm="closed", adapt=False)
        reader.model.eval()
        buckets = defaultdict(list)
        for r in rows:
            text = (
                "[INST] Answer the questions:\n\nQuestion: "
                + r["question"].rstrip("?").strip()
                + "?\n [/INST] The answer is:"
            )
            buckets[len(reader.tokenizer(text, add_special_tokens=True).input_ids)].append(r)
        path = folder / "answers.jsonl"
        assert not path.exists()
        control = {r["key"]: reader.generate(r["question"])[1] for r in rows[:8]}
        audit = {}
        count = 0
        with path.open("x", buffering=1) as f:
            for size, group in sorted(buckets.items(), key=lambda v: -len(v[1])):
                for offset in range(0, len(group), batch_size):
                    subset = group[offset : offset + batch_size]
                    tokens = greedy(reader, [r["question"] for r in subset])
                    for r, t in zip(subset, tokens, strict=True):
                        if r["key"] in control:
                            audit[r["key"]] = dict(
                                single=control[r["key"]], batch=t, equal=control[r["key"]] == t
                            )
                        answer = reader.tokenizer.decode(t, skip_special_tokens=True).strip()
                        s = primary_score(answer, r["aliases"])
                        f.write(
                            json.dumps(
                                dict(key=r["key"], answer=answer, tokens=t, score=s, prompt_length=size)
                            )
                            + "\n"
                        )
                        count += 1
                    progress("generate", count)
        assert count == len(rows) and len(audit) == len(control)
        save(
            folder / "COMPLETED.json",
            dict(
                arch=arch,
                shard=shard,
                shards=shards,
                rows=count,
                source=sha(source),
                answers=sha(path),
                time=now(),
                seconds=time.monotonic() - start,
                runtime=[torch.__version__, transformers.__version__, torch.cuda.get_device_name()],
                batch_size=batch_size,
                audit=audit,
                code=sha(Path(__file__)),
            ),
        )
        progress("complete", count)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("arch", choices=["icae", "xrag"])
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=64)
    a = p.parse_args()
    execute(a.source, a.folder, a.arch, a.shard, a.shards, a.batch_size)
