"""Recover original Wikipedia page identities for the released retrieval strings."""

import csv
import gzip
import hashlib
import json
import traceback

from qa.core import ASSETS, RUN, now, owned, save, sha

OUT = RUN / "popqa"

URL = "https://dl.fbaipublicfiles.com/dpr/wikipedia_split/psgs_w100.tsv.gz"


def digest(text):
    return hashlib.sha256(" ".join(text.split()).encode()).hexdigest()


def main():
    folder = OUT / "corpus"
    if (folder / "COMPLETED.json").exists():
        return
    with owned(folder):
        assert not (folder / "FAILED.json").exists(), "Preserved failure requires diagnosis"
        path = ASSETS / "raw/psgs_w100.tsv.gz"
        save(folder / "SOURCE.json", dict(url=URL, bytes=path.stat().st_size))
        records = json.loads((ASSETS / "raw/popqa.json").read_text())
        wanted = {digest(t) for r in records for t in r["passages"] if t.strip()}
        matched = {}
        with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
            reader = csv.reader(stream, delimiter="\t")
            header = next(reader)
            assert header[:3] == ["id", "text", "title"], header
            for i, row in enumerate(reader, 1):
                h = digest(row[1])
                if h in wanted:
                    matched.setdefault(h, []).append(dict(passage_id=row[0], title=row[2]))
                if i % 100000 == 0:
                    save(
                        folder / "progress.json",
                        dict(
                            time=now(),
                            phase="mapping_titles",
                            scanned_passages=i,
                            matched=len(matched),
                            wanted=len(wanted),
                        ),
                    )
        save(folder / "PAGE_MAP.json", matched)
        unmatched = sorted(wanted - set(matched))
        save(folder / "UNMATCHED.json", unmatched)
        save(
            folder / "COMPLETED.json",
            dict(
                time=now(),
                status="source_mapping_complete",
                unique_retrieval_passages=len(wanted),
                matched=len(matched),
                unmatched=len(unmatched),
                corpus_sha256=sha(path),
                page_map_sha256=sha(folder / "PAGE_MAP.json"),
                retrieval_source_sha256=sha(ASSETS / "raw/popqa.json"),
                scanned_passages=i,
            ),
        )


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        save(OUT / "corpus/FAILED.json", dict(time=now(), error=traceback.format_exc()))
        raise
