"""Run the matched PopQA training and evaluation stages in sequence."""

import argparse
import subprocess
import sys

from qa.core import RUN, freeze, read, sha, sources

OUT = RUN / "popqa"
ARCHS = ("xrag", "icae")


def prepare():
    from . import map_corpus, partition, prepare_inputs

    prepare_inputs.main()
    map_corpus.main()
    if not (OUT / "SPLIT.json").exists():
        partition.main()
    freeze(
        OUT / "CACHE_FREEZE.json",
        sources()
        + [OUT / n for n in ["SPLIT.json", "data/encoder_inputs.json", "corpus/PAGE_MAP.json"]],
    )


def cache():
    from . import controls

    for arch in ARCHS:
        for shard in range(4):
            subprocess.run(
                [sys.executable, "-m", "qa.popqa.cache", "--architecture", arch, "--shard", str(shard)],
                check=True,
            )
    controls.main()


def train():
    from . import configure

    if not (OUT / "TRAINING_FREEZE.json").exists():
        configure.prepare()
    for phase in ["screen", "final"]:
        if phase == "final" and not (OUT / "FINAL_RUNS_FREEZE.json").exists():
            configure.select()
        jobs = read(OUT / f"plans/{phase}.json")["jobs"]
        files = []
        for name, job in jobs.items():
            receipt = OUT / job["folder"] / "COMPLETED.json"
            if not receipt.exists():
                subprocess.run(
                    [sys.executable, "-m", "qa.popqa." + job["module"], *job["args"]], check=True
                )
            if job["module"] == "fit":
                record = read(receipt)
                assert record["config_sha256"] == sha(receipt.parent / "CONFIG.json")
                assert sha(record["checkpoint"]) == record["checkpoint_sha256"]
            files.append(receipt)
        freeze(OUT / f"phases/{phase}/COMPLETED.json", files)
    freeze(
        OUT / "CONFIRMATION_GATE.json", files + [OUT / "FINAL_RUNS_FREEZE.json", OUT / "SELECTION.json"]
    )


def evaluate():
    for name, job in read(OUT / "plans/final.json")["jobs"].items():
        arch = read(OUT / job["folder"] / "CONFIG.json")["architecture"]
        for phase in ("development", "confirmation"):
            if not (OUT / "evaluations" / phase / name / "COMPLETED.json").exists():
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "qa.popqa.evaluate",
                        "--architecture",
                        arch,
                        "--phase",
                        phase,
                        "--run-id",
                        name,
                    ],
                    check=True,
                )


def facts():
    from . import facts as task

    if not (OUT / "facts/INPUTS.json").exists():
        task.prepare()
    for arch in ARCHS:
        for arm in ("document", "full", "closed"):
            for seed in read(OUT / "EXPERIMENT.json")["seeds"]:
                task.evaluate(arch, arm, seed)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    stages = {f.__name__: f for f in (prepare, cache, train, evaluate, facts)}
    p.add_argument("stage", choices=stages)
    stages[p.parse_args().stage]()
