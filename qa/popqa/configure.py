"""Seal the bounded training experiment, then construct deterministic fit queues."""

from qa.core import ROOT, now, read, save, sha

from .dataset import OUT


def prepare():
    assert not (OUT / "TRAINING_FREEZE.json").exists(), "Training freeze is immutable"
    assert (OUT / "controls/COMPLETED.json").exists()
    # Fit separate references for the two backbones.
    shared = False
    save(OUT / "REFERENCE_PARITY.json", dict(shared_references=shared))
    families = [
        (a, arm) for a in ["xrag", "icae"] for arm in ["document", "wrong", "question", "constant"]
    ]
    families += [
        (a, arm) for a in (["xrag"] if shared else ["xrag", "icae"]) for arm in ["closed", "full"]
    ]
    spec = dict(
        time=now(),
        architectures=["xrag", "icae"],
        families=families,
        shared_references=shared,
        seeds=[112601, 112602, 112603, 112604, 112605],
        screen_seed=112600,
        learning_rates=[1e-5, 5e-5, 2e-4],
        screen_steps=256,
        final_steps=4096,
        effective_batch=16,
        microbatch=4,
        validate_every=128,
        rank=16,
        alpha=32,
        weight_decay=0.01,
        gradient_norm=1.0,
        precision="BF16 frozen decoder; FP32 trainable adapters and memory offsets",
        selection="Lowest mean canonical-answer-plus-EOS development NLL; LR ties choose smaller LR, checkpoint ties choose earlier step. Final fits restart from public weights.",
        exposure="Equal example order and answer-token exposure within paired seeds, and equal update budget. Prompt lengths and total input compute differ and will be reported.",
        stopping="All fits complete the fixed budget; development plateau is descriptive, never an adaptive extension or global convergence claim.",
        wrong="Training-only same-role rotating donor among 32 alias-excluded candidates; development and confirmation always use the SAME correct document as the document-trained arm.",
        constant="Train-only mean native document memory plus learned slot offset. Same learned offset is allowed in all four compressed arms.",
        question="Native question encoding; repeat 128 ICAE slots twice to the common 256-slot interface. This is an explicit interface convention.",
        output_vocabulary="Common 32000 original answer tokens; extra memory/placeholder vocabulary rows excluded in all controlled comparisons.",
        inference="Greedy, batch one, stop at EOS or 64 generated tokens; scoring canonical NLL excludes EOS, reports F1/EM/substring Match separately.",
        source_data="Official PopQA labels; released BM25 top ten, matching first 1024 base-token IDs in both encoders. Unknown pretraining exposure; group-disjoint test distribution is not iid PopQA.",
    )
    save(OUT / "EXPERIMENT.json", spec)
    jobs = {}
    for a in spec["architectures"]:
        jobs["native_" + a] = dict(
            folder="native/development/" + a, module="evaluate", args=["--architecture", a]
        )
    for lr_index, lr in enumerate(spec["learning_rates"]):
        for a, arm in families:
            name = f"screen_{a}_{arm}_lr{lr_index}"
            config = dict(
                architecture=a,
                arm=arm,
                seed=spec["screen_seed"],
                lr=lr,
                steps=spec["screen_steps"],
                microbatch=4,
                effective_batch=16,
                validate_every=128,
                warmup_steps=16,
                stage="screen",
            )
            save(OUT / "runs" / name / "CONFIG.json", config)
            jobs[name] = dict(folder="runs/" + name, module="fit", args=["--run-id", name])
    save(OUT / "plans/screen.json", dict(prerequisites=["controls/COMPLETED.json"], jobs=jobs))
    paths = [
        ROOT / "qa/popqa" / name
        for name in [
            "modeling.py",
            "reader.py",
            "dataset.py",
            "fit.py",
            "evaluate.py",
            "scoring.py",
            "configure.py",
        ]
    ]
    paths += [
        OUT / name
        for name in [
            "EXPERIMENT.json",
            "SPLIT.json",
            "CACHE_FREEZE.json",
            "REFERENCE_PARITY.json",
            "controls/DONORS.json",
            "controls/CHECK.json",
            "controls/xrag_constant.safetensors",
            "controls/icae_constant.safetensors",
            "controls/ELIGIBLE_ROLES.json",
        ]
    ]
    paths += [OUT / "runs" / name / "CONFIG.json" for name in jobs if name.startswith("screen_")]
    files = dict(read(OUT / "CACHE_FREEZE.json")["files"])
    files.update({str(p): sha(p) for p in paths})
    save(
        OUT / "TRAINING_FREEZE.json",
        dict(
            time=now(),
            files=files,
            prior_cache_freeze_sha256=sha(OUT / "CACHE_FREEZE.json"),
            confirmation_outcomes_accessed=False,
        ),
    )
    print(dict(shared_references=shared, screen_fits=len(families) * 3, final_fits=len(families) * 5))


def select():
    assert not (OUT / "SELECTION.json").exists(), "Do not change selected learning rates"
    spec = read(OUT / "EXPERIMENT.json")
    selected = {}
    jobs = {}
    assert (OUT / "phases/screen/COMPLETED.json").exists()
    for a, arm in spec["families"]:
        candidates = []
        for j, lr in enumerate(spec["learning_rates"]):
            name = f"screen_{a}_{arm}_lr{j}"
            receipt = read(OUT / "runs" / name / "COMPLETED.json")
            assert receipt["config"]["steps"] == spec["screen_steps"]
            candidates.append(
                dict(
                    lr=lr,
                    best_dev=receipt["best_dev"],
                    run_id=name,
                    receipt_sha256=sha(OUT / "runs" / name / "COMPLETED.json"),
                )
            )
        winner = min(candidates, key=lambda r: (r["best_dev"], r["lr"]))
        selected[a + ":" + arm] = dict(winner=winner, candidates=candidates)
    # Interleave seeds and interfaces so every family starts early; no result-based priority.
    for seed in spec["seeds"]:
        for a, arm in spec["families"]:
            name = f"final_{a}_{arm}_seed{seed}"
            config = dict(
                architecture=a,
                arm=arm,
                seed=seed,
                lr=selected[a + ":" + arm]["winner"]["lr"],
                steps=spec["final_steps"],
                microbatch=4,
                effective_batch=16,
                validate_every=128,
                warmup_steps=128,
                stage="final",
            )
            save(OUT / "runs" / name / "CONFIG.json", config)
            jobs[name] = dict(folder="runs/" + name, module="fit", args=["--run-id", name])
    save(OUT / "SELECTION.json", dict(time=now(), selection=selected, rule=spec["selection"]))
    save(OUT / "plans/final.json", dict(prerequisites=["phases/screen/COMPLETED.json"], jobs=jobs))
    save(
        OUT / "FINAL_RUNS_FREEZE.json",
        dict(
            time=now(),
            selection_sha256=sha(OUT / "SELECTION.json"),
            files={
                str(OUT / "runs" / name / "CONFIG.json"): sha(OUT / "runs" / name / "CONFIG.json")
                for name in jobs
            },
        ),
    )


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["prepare", "select"])
    args = p.parse_args()
    prepare() if args.action == "prepare" else select()
