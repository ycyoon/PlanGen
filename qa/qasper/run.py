"""Fit fixed-reader projectors, then evaluate retrieved paragraphs."""

import argparse

import torch

from qa.core import freeze, now, owned, read, save, sha, sources


def run(stage):
    if stage == "evidence":
        from qa.qasper import common as c
        from qa.qasper import experiment, prepare_data

        if not (c.OUT / "data/MANIFEST.json").exists():
            prepare_data.main()
        files = list((c.OUT / "data").glob("*.json"))
    else:
        from qa.retrieval import common as c
        from qa.retrieval import experiment, prepare, retrieval

        if not (c.OUT / "RETRIEVAL_INPUTS.json").exists():
            prepare.main()
        if not (c.OUT / "LEXICAL_RANKING.json").exists():
            data = read(c.OUT / "RETRIEVAL_INPUTS.json")
            save(
                c.OUT / "LEXICAL_RANKING.json",
                dict(
                    retrieval_inputs_sha256=sha(c.OUT / "RETRIEVAL_INPUTS.json"),
                    rankings=retrieval.lexical(data),
                ),
            )
        files = [
            c.OUT / "RETRIEVAL_INPUTS.json",
            c.OUT / "LEXICAL_RANKING.json",
            c.PARENT / "SELECTION.json",
        ]
    freeze(c.OUT / "SOURCE_MANIFEST.json", sources())
    freeze(c.OUT / "INPUTS.json", files)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    done = set()
    # A confirmation requires screens from every arm.
    jobs = c.jobs()
    for name in sorted(jobs, key=lambda n: n.startswith("confirm--") or n == "reference--test"):
        job = jobs[name]
        if (
            stage == "retrieval"
            and job["stage"] == "context"
            and not (c.OUT / "RETRIEVAL.json").exists()
        ):
            save(c.OUT / "RETRIEVAL.json", retrieval.build())
        if stage == "evidence":
            c.select()
        if not c.ready(name, done):
            raise RuntimeError(f"Unmet prerequisites or failed development check for {name}")
        dest = c.OUT / "jobs" / name
        with owned(dest):
            receipt = dest / "COMPLETED.json"
            if receipt.exists():
                rec = read(receipt)
                assert (
                    rec["job"] == job
                    and rec["source_sha256"] == c.verify()
                    and rec["inputs_sha256"] == c.verify_inputs()
                )
            else:
                print(name, flush=True)
                torch.manual_seed(job["seed"])

                def status(phase, **kw):
                    save(dest / "status.json", dict(time=now(), phase=phase, **kw))

                r = experiment.execute(job, dest, status)
                save(
                    receipt,
                    dict(
                        time=now(),
                        job=job,
                        source_sha256=c.verify(),
                        inputs_sha256=c.verify_inputs(),
                        hardware=torch.cuda.get_device_name(),
                        **r,
                    ),
                )
        done.add(name)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["evidence", "retrieval"])
    run(p.parse_args().stage)
