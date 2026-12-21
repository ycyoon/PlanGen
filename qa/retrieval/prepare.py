"""No gold information enters retrieval inputs or selection."""

import hashlib
import json
import tarfile

from qa.core import ASSETS, read, save, sha

from .common import OUT, PARENT


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def build():
    labels = read(PARENT / "data/test.json")
    needed = {r["paper_id"] for r in labels}
    archive = ASSETS / "raw/qasper-test-and-evaluator-v0.3.tgz"
    with tarfile.open(archive) as f:
        papers = json.load(f.extractfile("qasper-test-v0.3.json"))
    paragraphs = []
    paper_indices = {}
    for pid in sorted(needed):
        unique = {}
        for sec in papers[pid]["full_text"]:
            for para in sec["paragraphs"]:
                text = " ".join(para.split())
                if text:
                    unique.setdefault(text, len(unique))
        assert unique
        paper_indices[pid] = []
        for text, order in unique.items():
            idx = len(paragraphs)
            paragraphs.append(
                dict(index=idx, paper_id=pid, order=order, text=text, text_sha256=digest(text))
            )
            paper_indices[pid].append(idx)
    questions = [
        dict(
            index=i,
            key=r["key"],
            paper_id=r["paper_id"],
            question=r["question"],
            question_sha256=digest(r["question"]),
        )
        for i, r in enumerate(labels)
    ]
    assert len(questions) == 979 and len(needed) == 388
    return dict(
        paragraphs=paragraphs,
        paper_indices=paper_indices,
        questions=questions,
        archive_sha256=sha(archive),
        parent_labels_sha256=sha(PARENT / "data/test.json"),
    )


def main():
    result = build()
    save(OUT / "RETRIEVAL_INPUTS.json", result)
    print(
        json.dumps(
            dict(
                questions=len(result["questions"]),
                papers=len(result["paper_indices"]),
                paragraphs=len(result["paragraphs"]),
            )
        )
    )


if __name__ == "__main__":
    main()
