import csv
import gzip
import hashlib
import json
import tarfile

from qa.core import ASSETS, VENDOR, freeze, identity, now, owned, save, sha

from .common import OUT


def donors(rows, dataset):
    for row in rows:
        row["donors"] = []
        for seed in (6171, 6172, 6173):
            nonce = 0
            while True:
                h = hashlib.sha256(
                    f"followup-xrag:{dataset}:{seed}:{row['key']}:{nonce}".encode()
                ).digest()
                j = int.from_bytes(h[:8], "big") % len(rows)
                if rows[j]["passage_id"] != row["passage_id"]:
                    row["donors"].append(j)
                    break
                nonce += 1


def triviaqa():
    vendor = VENDOR / "xRAG"
    source = vendor / "data/eval/triviaqa"
    questions = [json.loads(s) for s in (source / "test.jsonl").read_text().splitlines()]
    retrieval = [
        json.loads(s) for s in (source / "retrieval/colbertv2/test.jsonl").read_text().splitlines()
    ]
    assert len(questions) == len(retrieval) == 11313
    rows = []
    for i, (q, r) in enumerate(zip(questions, retrieval)):
        assert q["question"] == r["query"] and r["topk"][0]["rank"] in (1, 2)
        d = r["topk"][0]
        rows.append(
            dict(
                index=i,
                key=q["id"],
                question=q["question"],
                aliases=q["answer"],
                passage=d["text"],
                passage_id=str(d["pid"]),
                provided_rank=d["rank"],
                question_sha256=hashlib.sha256(q["question"].encode()).hexdigest(),
                passage_sha256=hashlib.sha256(d["text"].encode()).hexdigest(),
            )
        )
    assert len({r["key"] for r in rows}) == len(rows)
    # Draws are keyed solely by question IDs and donor identity. No answers or model scores.
    # Each donor has a different passage ID; no rejection based on answer overlap.
    for row in rows:
        row["donors"] = []
        for seed in (6171, 6172, 6173):
            nonce = 0
            while True:
                h = hashlib.sha256(f"native-xrag:{seed}:{row['key']}:{nonce}".encode()).digest()
                j = int.from_bytes(h[:8], "big") % len(rows)
                if rows[j]["passage_id"] != row["passage_id"]:
                    row["donors"].append(j)
                    break
                nonce += 1
    save(OUT / "data/triviaqa.json", rows)


def main():
    triviaqa()
    with owned(OUT / "data_preparation"):
        downloaded = {"nq_open": ASSETS / "raw/nq-test.tar.gz", "webqa": ASSETS / "raw/webq-test.tar.gz"}
        panels = {}
        wanted = set()
        for dataset in ("nq_open", "webqa"):
            with tarfile.open(downloaded[dataset], "r:gz") as t:
                members = [m for m in t.getmembers() if m.isfile() and m.name.endswith(".json")]
                assert len(members) == 1
                raw = json.load(t.extractfile(members[0]))
            rows = []
            for i, r in enumerate(raw):
                assert (
                    isinstance(r["question"], str)
                    and r["question"]
                    and isinstance(r["answers"], list)
                    and r["answers"]
                    and r["ctxs"]
                )
                assert all(isinstance(s, str) and s for s in r["answers"])
                top = r["ctxs"][0]
                pid = str(top["id"])
                wanted.add(pid)
                rows.append(
                    dict(
                        index=i,
                        key=f"{dataset}:{i}",
                        question=r["question"],
                        aliases=r["answers"],
                        passage_id=pid,
                        retrieval_score=top["score"],
                        provided_rank=1,
                    )
                )
            panels[dataset] = rows
            save(
                OUT / "data" / f"{dataset}.eligibility.json",
                dict(
                    time=now(),
                    source_rows=len(raw),
                    eligible_rows=len(rows),
                    excluded_rows=0,
                    rule="All released test rows, first ranked retrieved passage; no answer/score-dependent exclusions",
                    retrieval_sha256=sha(downloaded[dataset]),
                ),
            )
        corpus = ASSETS / "raw/psgs_w100.tsv.gz"
        passages = {}
        scanned = 0
        with gzip.open(corpus, "rt", newline="") as f:
            reader = csv.DictReader(f, delimiter="\t")
            assert reader.fieldnames == ["id", "text", "title"], reader.fieldnames
            for row in reader:
                scanned += 1
                if row["id"] in wanted:
                    passages[row["id"]] = dict(text=row["text"], title=row["title"])
                if scanned % 100000 == 0:
                    save(
                        OUT / "data_preparation/status.json",
                        dict(
                            time=now(),
                            phase="scan_official_corpus",
                            scanned=scanned,
                            found=len(passages),
                            wanted=len(wanted),
                            **identity(),
                        ),
                    )
        assert set(passages) == wanted, ("Missing corpus passage IDs", len(wanted - set(passages)))
        for dataset, rows in panels.items():
            for row in rows:
                p = passages[row["passage_id"]]
                row.update(
                    passage=p["text"],
                    title=p["title"],
                    question_sha256=hashlib.sha256(row["question"].encode()).hexdigest(),
                    passage_sha256=hashlib.sha256(p["text"].encode()).hexdigest(),
                )
            donors(rows, dataset)
            save(OUT / "data" / f"{dataset}.json", rows)

        jobs = {
            f"cache--{d}--{s:02d}": dict(stage="cache", dataset=d, shard=s, shards=4)
            for d in ("triviaqa", "nq_open", "webqa")
            for s in range(4)
        }
        save(OUT / "JOBS.json", jobs)
        freeze(OUT / "DATA_MANIFEST.json", list((OUT / "data").glob("*.json")) + [OUT / "JOBS.json"])


if __name__ == "__main__":
    main()
