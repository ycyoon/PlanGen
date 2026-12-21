from qa.core import RUN

"""Fixed public encoders, chunked receipts; no answer generation or label fitting."""
import argparse
import hashlib
import json
import time
import traceback

import torch
from safetensors.torch import save_file

from qa.core import ASSETS, identity, now, owned, save, sha

from .modeling import NativeQA

OUT = RUN / "popqa"


def main(architecture, shard):
    folder = OUT / "cache" / f"{architecture}_{shard}"
    if (folder / "COMPLETED.json").exists():
        return
    with owned(folder):
        assert not (folder / "FAILED.json").exists()
        freeze = json.loads((OUT / "CACHE_FREEZE.json").read_text())
        for path, h in freeze["files"].items():
            assert sha(path) == h, ("Cache source/input changed", path)
        rows = json.loads((OUT / "data/encoder_inputs.json").read_text())
        assigned = [r for r in rows if r["index"] % 4 == shard]
        save(
            folder / "progress.json",
            dict(time=now(), phase="loading_model", completed=0, total=len(assigned)),
        )
        model = NativeQA(architecture)
        destination = ASSETS / "representations" / f"{architecture}_{shard}"
        destination.mkdir(parents=True, exist_ok=True)
        receipts = []
        start = time.monotonic()
        for offset in range(0, len(assigned), 64):
            chunk = assigned[offset : offset + 64]
            values = {}
            index = []
            for row in chunk:
                torch.cuda.synchronize()
                t = time.monotonic()
                ids = row["context_ids"] + (
                    [model.encoder_tokenizer.eos_token_id] if architecture == "xrag" else []
                )
                memory = model.encode_token_ids(ids)
                torch.cuda.synchronize()
                doc_seconds = time.monotonic() - t
                if architecture == "icae":
                    assert (
                        len(ids) == row["context_tokens"]
                        and ids == row["context_ids"]
                        and memory.shape == (256, 4096)
                    )
                else:
                    assert memory.shape == (1, 4096)
                doc_feature = model.last_encoder_vector if architecture == "xrag" else None
                torch.cuda.synchronize()
                t = time.monotonic()
                question, qids = model.encode(row["question"], 512)
                torch.cuda.synchronize()
                query_seconds = time.monotonic() - t
                values.setdefault("document", []).append(memory)
                values.setdefault("question", []).append(question)
                if architecture == "xrag":
                    values.setdefault("query_features", []).append(model.last_encoder_vector[0])
                    values.setdefault("document_features", []).append(doc_feature[0])
                index.append(
                    dict(
                        index=row["index"],
                        key=row["key"],
                        document_tokens=len(ids),
                        question_tokens=len(qids),
                        document_slots=memory.shape[0],
                        question_slots=question.shape[0],
                        document_encoding_seconds=doc_seconds,
                        question_encoding_seconds=query_seconds,
                        base_context_ids_sha256=row["visible_ids_sha256"],
                        actual_encoder_ids_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                    )
                )
                save(
                    folder / "progress.json",
                    dict(
                        time=now(),
                        phase="encoding",
                        completed=offset + len(index),
                        total=len(assigned),
                        seconds_per_question=(time.monotonic() - start) / (offset + len(index)),
                    ),
                )
            tensors = {k: torch.stack(v).contiguous() for k, v in values.items()}
            target = destination / f"{offset:05d}.safetensors"
            assert not target.exists(), "Preserve prior partial evidence; diagnose before retry"
            temporary = target.with_suffix(".partial")
            save_file(tensors, str(temporary))
            temporary.replace(target)
            receipt = dict(offset=offset, items=index, path=str(target), sha256=sha(target))
            save(folder / f"chunk_{offset:05d}.json", receipt)
            receipts.append(receipt)
            del tensors, values
        save(folder / "INDEX.json", receipts)
        save(
            folder / "COMPLETED.json",
            dict(
                time=now(),
                status="fixed_representations_complete",
                architecture=architecture,
                shard=shard,
                questions=len(assigned),
                index_sha256=sha(folder / "INDEX.json"),
                freeze_sha256=sha(OUT / "CACHE_FREEZE.json"),
                max_gpu_memory_bytes=torch.cuda.max_memory_allocated(),
                **identity(),
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--architecture", choices=["xrag", "icae"], required=True)
    p.add_argument("--shard", type=int, choices=range(4), required=True)
    args = p.parse_args()
    try:
        main(args.architecture, args.shard)
    except BaseException:
        save(
            OUT / "cache" / f"{args.architecture}_{args.shard}" / "FAILED.json",
            dict(time=now(), error=traceback.format_exc(), **identity()),
        )
        raise
