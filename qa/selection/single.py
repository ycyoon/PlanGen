"""One prompt per call, before any QA adaptation. Append only complete question pairs."""
import argparse
import json
import os
import time
from pathlib import Path

import torch
import transformers

from qa.core import RUN, lines, now, owned, save, sha
from qa.popqa.metrics import primary_score
from qa.popqa.reader import Reader

SHORT = "Answer with only the shortest correct answer. Do not explain or repeat the question."


class QuestionReader(Reader):
    short = False

    def prompt_embeddings(self, question, memory=None, full_text=None):
        assert memory is None and full_text is None
        if not self.short:
            return super().prompt_embeddings(question)
        text = "[INST] Answer the questions:\n\nQuestion: " + question.rstrip("?").strip()
        text += "?\n\n\n" + SHORT + " [/INST] The answer is:"
        return self.token_embeddings(self.tokenizer(text, add_special_tokens=True).input_ids)


def run(base, architecture, shard, shards, reader=None):
    assert 0 <= shard < shards
    source = base / "inputs/questions.jsonl"
    rows = list(lines(source))[shard::shards]
    folder = base / "single" / f"{architecture}_{shard:02d}"
    with owned(folder):
        path = folder / "answers.jsonl"
        done = folder / "COMPLETED.json"
        script = sha(Path(__file__))
        identity = dict(arch=architecture, shard=shard, shards=shards, source=sha(source),
                        code=script, batch_size=1, torch=torch.__version__,
                        transformers=transformers.__version__, gpu=torch.cuda.get_device_name())
        if done.exists():
            from qa.core import read
            r = read(done)
            assert r["source"] == identity["source"] and r["code"] == script
            assert r["answers"] == sha(path) and r["rows"] == len(rows)
            return
        start = time.monotonic()
        def progress(phase, n):
            save(folder / "progress.json", dict(**identity, phase=phase, pid=os.getpid(),
                time=now(), completed=n, total=len(rows), elapsed=time.monotonic()-start))
        prior = list(lines(path)) if path.exists() else []
        for idx, record in enumerate(prior):
            assert record["key"] == rows[idx]["key"] and record["code"] == script
            for arm in ("unadapted", "short"):
                assert record[arm]["score"] == primary_score(record[arm]["answer"],rows[idx]["aliases"])
        progress("load",len(prior))
        torch.manual_seed(112600)
        torch.set_num_threads(2)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        if reader is None:
            reader = QuestionReader(architecture, arm="closed", adapt=False)
        reader.model.eval()
        with path.open("a", buffering=1) as f:
            for i in range(len(prior),len(rows)):
                r = rows[i]
                record = dict(key=r["key"],code=script)
                for arm in ("unadapted", "short"):
                    reader.short = arm == "short"
                    answer,tokens = reader.generate(r["question"])
                    record[arm] = dict(answer=answer,tokens=tokens,score=primary_score(answer,r["aliases"]),
                                       prompt_length=reader.last_prompt_tokens)
                f.write(json.dumps(record)+"\n")
                if i % 4 == 0:
                    progress("generate",i+1)
        assert sum(1 for _ in lines(path)) == len(rows)
        save(done, dict(**identity, rows=len(rows), answers=sha(path), time=now()))
        progress("complete",len(rows))
        return reader


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("architecture",choices=["xrag","icae"])
    p.add_argument("shard",type=int)
    p.add_argument("--shards",type=int,default=32)
    p.add_argument("--base",type=Path,default=RUN/"selection")
    a=p.parse_args()
    run(a.base,a.architecture,a.shard,a.shards)
