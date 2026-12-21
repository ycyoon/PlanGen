"""Finite, equal-exposure decoder fits with complete development trajectories."""

import argparse
import math
import random
import time
import traceback

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from qa.core import ASSETS, identity, now, owned, read, save, sha

from .dataset import OUT, CacheBank, Data, model_memory
from .reader import Reader


def verify_freeze():
    freeze = read(OUT / "TRAINING_FREEZE.json")
    for path, expected in freeze["files"].items():
        assert sha(path) == expected, ("Frozen source changed", path)
    import peft
    import transformers

    assert transformers.__version__ == "4.48.2" and peft.__version__ == "0.14.0"
    return sha(OUT / "TRAINING_FREEZE.json")


def model_arguments(row, arm, bank, constant, donors=None, position=None):
    donor = None
    if arm == "wrong" and donors is not None:
        candidates = donors[str(row["index"])]
        donor = candidates[position % len(candidates)]
    return row, model_memory(bank, row, arm, constant, donor), arm


@torch.no_grad()
def development(model, rows, arm, bank, constant, microbatch):
    model.model.eval()
    total = 0.0
    for start in range(0, len(rows), microbatch):
        batch = [model_arguments(r, arm, bank, constant) for r in rows[start : start + microbatch]]
        loss = model.batch_loss(batch)
        assert torch.isfinite(loss)
        total += float(loss) * len(batch)
    model.model.train()
    return total / len(rows)


def main(run_id):
    config = read(OUT / "runs" / run_id / "CONFIG.json")
    folder = OUT / "runs" / run_id
    if (folder / "COMPLETED.json").exists():
        return
    with owned(folder):
        freeze_sha = verify_freeze()
        config_sha = sha(folder / "CONFIG.json")
        if config["stage"] == "final":
            final_freeze = read(OUT / "FINAL_RUNS_FREEZE.json")
            assert final_freeze["files"][str(folder / "CONFIG.json")] == config_sha
            assert sha(OUT / "SELECTION.json") == final_freeze["selection_sha256"]
        torch.set_num_threads(2)
        torch.manual_seed(config["seed"])
        np.random.seed(config["seed"])
        data = Data()
        train = data.role("train")
        dev = data.role("model_dev")
        architecture = config["architecture"]
        arm = config["arm"]
        seed = config["seed"]
        bank = CacheBank(architecture) if arm not in ("closed", "full") else None
        constant = (
            load_file(str(OUT / "controls" / (architecture + "_constant.safetensors")))["constant"]
            if bank
            else None
        )
        donors = read(OUT / "controls/DONORS.json")
        model = Reader(architecture, arm, seed, adapt=True)
        model.model.train()
        optimizer = torch.optim.AdamW(
            list(model.parameters.values()),
            lr=config["lr"],
            betas=(0.9, 0.999),
            eps=1e-8,
            weight_decay=0.01,
        )
        checkpoint_dir = ASSETS / "fits" / run_id
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        assert not (checkpoint_dir / "best.safetensors").exists(), (
            "Do not overwrite prior scientific fit"
        )
        order = []
        epoch = 0
        while len(order) < config["steps"] * config["effective_batch"]:
            indices = list(range(len(train)))
            random.Random(seed + 1000003 * epoch).shuffle(indices)
            order.extend(indices)
            epoch += 1

        def checkpoint(name):
            path = checkpoint_dir / (name + ".safetensors")
            temporary = path.with_suffix(".partial")
            save_file(
                {n: p.detach().cpu().contiguous() for n, p in model.parameters.items()}, str(temporary)
            )
            temporary.replace(path)
            return str(path)

        initial = development(model, dev, arm, bank, constant, config["microbatch"])
        best = initial
        best_step = 0
        best_path = checkpoint("best")
        history = [dict(step=0, dev_nll_with_eos=initial, best=best)]
        save(folder / "HISTORY.json", history)
        started = time.monotonic()
        micro = config["microbatch"]
        effective = config["effective_batch"]
        assert effective % micro == 0
        for step in range(1, config["steps"] + 1):
            optimizer.zero_grad(set_to_none=True)
            warmup = config["warmup_steps"]
            scale = (
                min(1.0, step / warmup)
                * 0.5
                * (1 + math.cos(math.pi * max(0, step - warmup) / max(1, config["steps"] - warmup)))
            )
            for group in optimizer.param_groups:
                group["lr"] = config["lr"] * scale
            batch_indices = order[(step - 1) * effective : step * effective]
            training_loss = 0.0
            for start in range(0, effective, micro):
                batch = [
                    model_arguments(
                        train[i],
                        arm,
                        bank,
                        constant,
                        donors if arm == "wrong" else None,
                        seed + (step - 1) * effective + start + j,
                    )
                    for j, i in enumerate(batch_indices[start : start + micro])
                ]
                loss = model.batch_loss(batch) / (effective / micro)
                assert torch.isfinite(loss), ("Nonfinite training loss", step)
                loss.backward()
                training_loss += float(loss.detach())
            norm = torch.nn.utils.clip_grad_norm_(
                list(model.parameters.values()), 1.0, error_if_nonfinite=True
            )
            optimizer.step()
            if step % config["validate_every"] == 0 or step == config["steps"]:
                value = development(model, dev, arm, bank, constant, micro)
                if value < best:
                    best = value
                    best_step = step
                    best_path = checkpoint("best")
                history.append(
                    dict(
                        step=step,
                        dev_nll_with_eos=value,
                        best=best,
                        training_loss=training_loss,
                        gradient_norm=float(norm),
                        elapsed_seconds=time.monotonic() - started,
                    )
                )
                save(folder / "HISTORY.json", history)
                model.check_frozen()
                # Independent process failure can be diagnosed without losing the latest state.
                checkpoint("last")
                tmp = checkpoint_dir / "optimizer.partial"
                torch.save(dict(optimizer=optimizer.state_dict(), step=step), tmp)
                tmp.replace(checkpoint_dir / "optimizer.pt")
            if step % 8 == 0 or step == 1:
                save(
                    folder / "progress.json",
                    dict(
                        time=now(),
                        step=step,
                        total=config["steps"],
                        training_loss=training_loss,
                        best_dev=best,
                        best_step=best_step,
                        seconds_per_step=(time.monotonic() - started) / step,
                        remaining_seconds=(time.monotonic() - started) / step * (config["steps"] - step),
                    ),
                )
        verify_freeze()
        assert sha(folder / "CONFIG.json") == config_sha
        recent = [h["best"] for h in history[-5:]]
        plateau = len(recent) == 5 and (recent[0] - recent[-1]) / max(abs(recent[0]), 1e-12) < 0.001
        save(
            folder / "COMPLETED.json",
            dict(
                time=now(),
                status="fixed_budget_completed",
                run_id=run_id,
                config=config,
                training_examples=config["steps"] * effective,
                target_definition="canonical answer plus EOS; mean per example",
                best_step=best_step,
                best_dev=best,
                checkpoint=best_path,
                checkpoint_sha256=sha(best_path),
                history_sha256=sha(folder / "HISTORY.json"),
                config_sha256=config_sha,
                freeze_sha256=freeze_sha,
                convergence="observed_development_plateau" if plateau else "max_cap_nonconverged",
                convergence_rule="best development NLL improves <0.1% over final four 128-step checks; not a global optimum certificate",
                elapsed_seconds=time.monotonic() - started,
                max_gpu_memory_bytes=torch.cuda.max_memory_allocated(),
                frozen_check=model.check_frozen(),
                **identity(),
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run-id", required=True)
    args = p.parse_args()
    try:
        main(args.run_id)
    except BaseException:
        save(
            OUT / "runs" / args.run_id / "FAILED.json",
            dict(time=now(), error=traceback.format_exc(), **identity()),
        )
        raise
