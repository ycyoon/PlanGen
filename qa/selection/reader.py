"""Fixed encoders and already-trained QA checkpoints for the new routing cohort."""

import argparse
import json
import time

import torch
from safetensors.torch import load_file, save_file

from qa.core import identity, now, owned, read, save, sha
from qa.jobs import progress

from .prepare import OLD, A, inputs


def verify_allocation():
    return sha(A / "inputs/COMPLETED.json")


def fit_receipt(architecture, seed, arm):
    return read(OLD / "runs" / f"final_{architecture}_{arm}_seed{seed}" / "COMPLETED.json")


from qa.popqa.evaluate import load_adapter
from qa.popqa.metrics import primary_score
from qa.popqa.modeling import NativeQA
from qa.popqa.reader import Reader


class Bank:
    def __init__(self, architecture, wanted=None, load=True):
        self.index = {}
        self.values = {}
        for shard in range(4):
            folder = A / "cache" / f"{architecture}_{shard}"
            receipt = read(folder / "COMPLETED.json")
            assert sha(folder / "INDEX.json") == receipt["index_sha256"]
            for block in read(folder / "INDEX.json"):
                if load and (wanted is None or any(r["index"] in wanted for r in block["items"])):
                    assert sha(block["path"]) == block["sha256"]
                    self.values[block["path"]] = load_file(block["path"])["document"]
                for j, row in enumerate(block["items"]):
                    self.index[row["index"]] = (block["path"], j, row)

    def get(self, index):
        path, j, row = self.index[index]
        return self.values[path][j]

    def metadata(self, index):
        return self.index[index][2]


def cache(folder, config):
    freeze = verify_allocation()
    architecture = config["architecture"]
    shard = config["shard"]
    rows = [r for r in inputs() if r["index"] % 4 == shard]
    progress(folder, "loading_encoder", completed=0, total=len(rows))
    model = NativeQA(architecture)
    blocks = []
    started = time.monotonic()
    for offset in range(0, len(rows), 64):
        memories = []
        metadata = []
        for row in rows[offset : offset + 64]:
            ids = row["context_ids"] + (
                [model.encoder_tokenizer.eos_token_id] if architecture == "xrag" else []
            )
            torch.cuda.synchronize()
            t = time.perf_counter()
            memory = model.encode_token_ids(ids)
            torch.cuda.synchronize()
            assert memory.shape == (1 if architecture == "xrag" else 256, 4096)
            memories.append(memory)
            metadata.append(dict(index=row["index"], document_encoding_seconds=time.perf_counter() - t))
            progress(
                folder,
                "encoding",
                completed=offset + len(memories),
                total=len(rows),
                elapsed_seconds=time.monotonic() - started,
            )
        path = folder / f"chunk_{offset:05d}.safetensors"
        assert not path.exists()
        save_file({"document": torch.stack(memories).contiguous()}, str(path))
        block = dict(path=str(path), sha256=sha(path), items=metadata)
        blocks.append(block)
        save(folder / f"chunk_{offset:05d}.json", block)
    save(folder / "INDEX.json", blocks)
    save(
        folder / "COMPLETED.json",
        dict(
            time=now(),
            rows=len(rows),
            config=config,
            index_sha256=sha(folder / "INDEX.json"),
            freeze_sha256=freeze,
            **identity(),
        ),
    )


def evaluate(folder, config):
    verify_allocation()
    architecture = config["architecture"]
    seed = config["seed"]
    arm = config["arm"]
    phase = config["phase"]
    rows = [r for r in inputs() if (r["role"] == "confirmation") == (phase == "confirmation")]
    bank = Bank(architecture, wanted={r["index"] for r in rows}, load=arm == "document")
    progress(folder, "loading_reader", completed=0, total=len(rows))
    receipt = fit_receipt(architecture, seed, arm)
    model = Reader(architecture, arm, seed, adapt=True)
    load_adapter(model, receipt)
    model.model.gradient_checkpointing_disable()
    constant = load_file(str(OLD / "controls" / f"{architecture}_constant.safetensors"))["constant"]
    donors = read(A / "data/DONORS.json")
    modes = ["normal", "zero", "donor"] if arm == "document" and phase == "development" else ["normal"]
    started = time.monotonic()
    count = 0
    with (folder / "PREDICTIONS.jsonl").open("x") as f, torch.inference_mode():
        for row in rows:
            for mode in modes:
                memory = (
                    None
                    if arm == "closed"
                    else constant
                    if arm == "constant"
                    else bank.get(donors[str(row["index"])] if mode == "donor" else row["index"])
                )
                model.zero_memory = mode == "zero"
                torch.cuda.synchronize()
                t = time.perf_counter()
                answer, tokens = model.generate(row["question"], memory)
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - t
                record = dict(
                    index=row["index"],
                    key=row["key"],
                    role=row["role"],
                    mode=mode,
                    arm=arm,
                    answer=answer,
                    tokens=tokens,
                    score=primary_score(answer, row["aliases"]),
                    generation_seconds=elapsed,
                    document_encoding_seconds=bank.metadata(row["index"])["document_encoding_seconds"],
                )
                f.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                count += 1
                if count % 16 == 0:
                    f.flush()
                    progress(
                        folder,
                        "predicting",
                        completed=count,
                        total=len(rows) * len(modes),
                        elapsed_seconds=time.monotonic() - started,
                    )
    model.check_frozen()
    save(
        folder / "COMPLETED.json",
        dict(
            time=now(),
            rows=count,
            config=config,
            predictions_sha256=sha(folder / "PREDICTIONS.jsonl"),
            checkpoint_sha256=receipt["checkpoint_sha256"],
            freeze_sha256=verify_allocation(),
            **identity(),
        ),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("arch", choices=["icae", "xrag"])
    args = p.parse_args()
    jobs = [
        (cache, A / "cache" / f"{args.arch}_{i}", dict(architecture=args.arch, shard=i))
        for i in range(4)
    ]
    for phase in ["development", "confirmation"]:
        for seed in range(112601, 112606):
            arms = ["document", "closed"] + (["constant"] if phase == "development" else [])
            for arm in arms:
                jobs.append(
                    (
                        evaluate,
                        A / "evaluations" / phase / f"{args.arch}_{arm}_{seed}",
                        dict(architecture=args.arch, seed=seed, arm=arm, phase=phase),
                    )
                )
    import gc

    for fn, folder, cfg in jobs:
        with owned(folder):
            if not (folder / "COMPLETED.json").exists():
                fn(folder, cfg)
                gc.collect()
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
