from qa.core import ROOT, RUN, read, sha

OUT = RUN / "retrieval"
PARENT = RUN / "qasper"
SEEDS = tuple(range(501, 511))
POLICIES = ("tfidf_k1", "tfidf_k3", "sfr_k1", "sfr_k3")
SHARDS = 4


def jobs():
    j = {f"retrieval--{s}": dict(stage="retrieval", shard=s, seed=501) for s in range(SHARDS)}
    j.update({f"context--{s}": dict(stage="context", shard=s, seed=501) for s in range(SHARDS)})
    j.update({f"mean--{s}": dict(stage="mean", seed=s) for s in SEEDS})
    j.update(
        {f"eval--{p}--{s}": dict(stage="evaluation", policy=p, seed=s) for p in POLICIES for s in SEEDS}
    )
    return j


def verify():
    for rel, h in read(OUT / "SOURCE_MANIFEST.json")["files"].items():
        assert sha(ROOT / rel) == h, ("Frozen source changed", rel)
    return sha(OUT / "SOURCE_MANIFEST.json")


def verify_inputs():
    for rel, h in read(OUT / "INPUTS.json")["files"].items():
        assert sha(ROOT / rel) == h, ("Input changed", rel)
    return sha(OUT / "INPUTS.json")


def ready(name, done):
    stage = jobs()[name]["stage"]
    if stage in ("retrieval", "mean"):
        return True
    if stage == "context":
        return (OUT / "RETRIEVAL.json").exists()
    return all(f"context--{s}" in done for s in range(SHARDS))


def donor_indices(rows):
    return [
        next(
            (i + d) % len(rows)
            for d in range(1, len(rows))
            if rows[(i + d) % len(rows)]["paper_id"] != r["paper_id"]
        )
        for i, r in enumerate(rows)
    ]
