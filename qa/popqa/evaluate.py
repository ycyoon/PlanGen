"""Fixed generation and answer-token scoring, with selection/confirmation separation."""

import argparse
import json
import time
import traceback

import torch
from safetensors.torch import load_file

from qa.core import identity, now, owned, read, save, sha

from .dataset import OUT, CacheBank, Data, model_memory
from .fit import verify_freeze
from .interventions import InterventionReader as Reader
from .scoring import score


def load_adapter(model, receipt):
    assert sha(receipt["checkpoint"]) == receipt["checkpoint_sha256"]
    weights = load_file(receipt["checkpoint"], device="cuda")
    assert set(weights) == set(model.parameters)
    with torch.no_grad():
        for name, value in weights.items():
            model.parameters[name].copy_(value)
    model.model.eval()


def main(architecture, run_id, phase):
    native = run_id == "native"
    name = architecture if native else run_id
    folder = OUT / ("native" if native else "evaluations") / phase / name
    if (folder / "COMPLETED.json").exists():
        return
    with owned(folder):
        torch.set_num_threads(2)
        freeze_sha = verify_freeze()
        if phase == "confirmation":
            gate = read(OUT / "CONFIRMATION_GATE.json")
            for path, h in gate["files"].items():
                assert sha(path) == h, ("Confirmation gate changed", path)
        data = Data()
        bank = CacheBank(architecture)
        constant = load_file(str(OUT / "controls" / (architecture + "_constant.safetensors")))[
            "constant"
        ]
        donors = read(OUT / "controls/DONORS.json")
        if native:
            model = Reader(architecture)
            arm = "document"
            receipt = None
            roles = ["model_dev"]
            modes = ["document", "closed", "full"]
        else:
            receipt = read(OUT / "runs" / run_id / "COMPLETED.json")
            config = receipt["config"]
            assert architecture == config["architecture"]
            arm = config["arm"]
            model = Reader(architecture, arm, config["seed"], adapt=True)
            load_adapter(model, receipt)
            roles = ["router_train", "router_dev"] if phase == "development" else ["confirmation"]
            modes = ["normal", "zero", "donor"] if arm == "document" else ["normal"]
            if phase == "confirmation":
                if arm == "document":
                    modes.extend(["remove", "mean"])
                if arm == "constant":
                    modes.extend(["zero", "remove"])
        assigned = [(role, r, mode) for role in roles for r in data.role(role) for mode in modes]
        path = folder / "PREDICTIONS.jsonl"
        assert not path.exists(), "Preserve partial predictions before any diagnosed restart"
        start = time.monotonic()
        summaries = {}
        with path.open("x") as stream, torch.inference_mode():
            for count, (role, row, mode) in enumerate(assigned, 1):
                effective_arm = mode if native else arm
                donor = donors[str(row["index"])][0] if mode == "donor" else None
                memory = model_memory(bank, row, effective_arm, constant, donor)
                if mode == "mean":
                    memory = constant
                model.remove_memory_slots = mode == "remove"
                model.zero_memory = mode == "zero"
                full = {"token_ids": row["context_ids"][1:]} if effective_arm == "full" else None
                torch.cuda.synchronize()
                t = time.monotonic()
                answer, tokens = model.generate(row["question"], memory, full)
                torch.cuda.synchronize()
                generation_seconds = time.monotonic() - t
                nll = float(
                    model.loss(row["question"], row["canonical"], memory, full, include_eos=False)
                )
                assert nll == nll and abs(nll) < 1e5
                record = dict(
                    index=row["index"],
                    key=row["key"],
                    role=role,
                    mode=mode,
                    arm=effective_arm,
                    architecture=architecture,
                    run_id=run_id,
                    answer=answer,
                    tokens=tokens,
                    score=score(answer, row["aliases"]),
                    prompt_tokens=model.last_prompt_tokens,
                    generation_head_steps=len(tokens) + int(len(tokens) < 64),
                    canonical_nll_without_eos=nll,
                    generation_seconds=generation_seconds,
                    encoder_metadata=bank.metadata(row["index"]),
                    donor_index=donor,
                )
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                scores = summaries.setdefault(role + ":" + mode, [])
                scores.append([record["score"]["f1"], nll])
                if count % 16 == 0 or count == len(assigned):
                    stream.flush()
                    save(
                        folder / "progress.json",
                        dict(
                            time=now(),
                            completed=count,
                            total=len(assigned),
                            seconds_per_prediction=(time.monotonic() - start) / count,
                            remaining_seconds=(time.monotonic() - start)
                            / count
                            * (len(assigned) - count),
                        ),
                    )
        verify_freeze()
        save(
            folder / "COMPLETED.json",
            dict(
                time=now(),
                status="fixed_qa_predictions_complete",
                phase=phase,
                architecture=architecture,
                run_id=run_id,
                rows=len(assigned),
                predictions_sha256=sha(path),
                freeze_sha256=freeze_sha,
                checkpoint_sha256=receipt["checkpoint_sha256"] if receipt else None,
                summaries={
                    k: dict(
                        n=len(v),
                        f1=100 * sum(x[0] for x in v) / len(v),
                        nll=sum(x[1] for x in v) / len(v),
                    )
                    for k, v in summaries.items()
                },
                cost_scope="GPU generation wall time plus separately cached encoding times; retrieval time is not measured; shared-device interference possible",
                **identity(),
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--architecture", choices=["xrag", "icae"], required=True)
    p.add_argument("--run-id", default="native")
    p.add_argument("--phase", choices=["development", "confirmation"], default="development")
    args = p.parse_args()
    try:
        main(args.architecture, args.run_id, args.phase)
    except BaseException:
        folder = (
            OUT
            / ("native" if args.run_id == "native" else "evaluations")
            / args.phase
            / (args.architecture if args.run_id == "native" else args.run_id)
        )
        save(folder / "FAILED.json", dict(time=now(), error=traceback.format_exc(), **identity()))
        raise
