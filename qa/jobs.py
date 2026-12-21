"""Serial, resumable entry point. One process per model job releases GPU memory."""

import argparse
import subprocess
import sys

from qa.core import ROOT, RUN, now, owned, read, save, sha


def progress(folder, phase, **kw):
    save(folder / "progress.json", dict(phase=phase, time=now(), **kw))


def validate(folder):
    r = read(folder / "COMPLETED.json")
    for p, h in r["files"].items():
        if sha(folder / p) != h:
            raise ValueError(p)
    return r


def jobs(stage):
    plans = read(ROOT / "qa/plans.json")
    if stage == "cache":
        return read(RUN / "xrag/JOBS.json")
    if stage == "controls":
        return plans["C3"]
    if stage == "capacity":
        return plans["F3"]
    if stage == "adapt":
        return plans["T17"]
    if stage == "likelihood":
        return read(RUN / "likelihood/JOBS.json")
    if stage == "batch4":
        return {"batch4": dict(shard=0, shards=1)}
    if stage == "native":
        return {
            f"{d}_{style}": dict(dataset=d, prompt=style, shard=0, shards=1)
            for d in ["triviaqa", "nq_open", "webqa"]
            for style in ["original", "short"]
        }


def worker(stage, name):
    c = jobs(stage)[name]
    if stage == "likelihood":
        from qa.xrag.likelihood.worker import run

        if not (RUN / "likelihood/jobs" / name / "COMPLETED.json").exists():
            run(name)
        validate(RUN / "likelihood/jobs" / name)
        return
    out = "extensions" if stage in ("adapt", "capacity") else "xrag"
    folder = RUN / out / "jobs" / name
    with owned(folder):
        if (folder / "COMPLETED.json").exists():
            assert validate(folder)["config"] == c
            return
        if stage in ("cache", "native", "batch4"):
            from qa.xrag import batch4, native

            {"cache": native.encode, "native": native.evaluate, "batch4": batch4.evaluate}[stage](
                c, folder
            )
            result = dict(files={n: sha(folder / n) for n in read(folder / "RESULT.json")["files"]})
        else:
            if stage == "controls":
                from qa.xrag.controls import run
            elif stage == "capacity":
                from qa.popqa.capacity import run
            else:
                from qa.facts.adapt import run
            result = run(folder, c)
        save(folder / "COMPLETED.json", dict(time=now(), config=c, **result))
        validate(folder)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "stage", choices=["cache", "controls", "native", "batch4", "likelihood", "capacity", "adapt"]
    )
    p.add_argument("--job")
    a = p.parse_args()
    if a.job:
        worker(a.stage, a.job)
    else:
        for name in jobs(a.stage):
            print(name, flush=True)
            subprocess.run([sys.executable, "-m", "qa.jobs", a.stage, "--job", name], check=True)
