"""Outcome-blind official QASPER evidence-conditional QA; no new annotation."""

import collections
import hashlib
import json
import tarfile

from qa.core import ASSETS, now, save, sha

from .common import OUT


def norm(s):
    return " ".join(s.split())


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def main():
    from transformers import AutoTokenizer

    from qa.core import model_dir

    tok = AutoTokenizer.from_pretrained(
        str(model_dir("Hannibal046/xrag-7b")), local_files_only=True, use_fast=False, add_eos_token=False
    )
    rtok = AutoTokenizer.from_pretrained(
        str(model_dir("Salesforce/SFR-Embedding-Mistral")), local_files_only=True
    )
    archives = ASSETS / "raw"
    report = {}
    sets = {}
    for split in ("train", "dev", "test"):
        path = archives / (
            "qasper-test-and-evaluator-v0.3.tgz" if split == "test" else "qasper-train-dev-v0.3.tgz"
        )
        with tarfile.open(path) as f:
            data = json.load(f.extractfile(f"qasper-{split}-v0.3.json"))
        rows = []
        excluded = collections.Counter()
        for paper_id, paper in sorted(data.items()):
            paragraphs = [norm(p) for section in paper["full_text"] for p in section["paragraphs"]]
            for qa in paper["qas"]:
                annotations = []
                for ann in qa["answers"]:
                    a = ann["answer"]
                    if a["unanswerable"] or a.get("yes_no") is not None:
                        continue
                    answer = (
                        ", ".join(a["extractive_spans"])
                        if a["extractive_spans"]
                        else a["free_form_answer"]
                    )
                    ev = [norm(e) for e in a["evidence"]]
                    if answer.strip() and ev and all(e in paragraphs for e in ev):
                        annotations.append((answer.strip(), ev))
                if not annotations:
                    excluded["no_supported_nonboolean_gold"] += 1
                    continue
                aliases = list(dict.fromkeys(a for a, _ in annotations))
                ev_set = {e for _, ev in annotations for e in ev}
                evidence = "\n\n".join(dict.fromkeys(p for p in paragraphs if p in ev_set))
                ids = rtok(evidence, add_special_tokens=True).input_ids
                qids = tok(qa["question"], add_special_tokens=False).input_ids
                canonical = aliases[0]
                target_ids = tok(" " + canonical, add_special_tokens=False).input_ids + [
                    tok.eos_token_id
                ]
                if not 16 <= len(ids) <= 2048:
                    excluded["evidence_outside_16_2048"] += 1
                    continue
                if len(qids) > 128 or len(target_ids) > 64:
                    excluded["question_or_answer_length"] += 1
                    continue
                rows.append(
                    dict(
                        key=qa["question_id"],
                        paper_id=paper_id,
                        question=qa["question"],
                        evidence=evidence,
                        aliases=aliases,
                        canonical=canonical,
                        target_ids=target_ids,
                        encoder_ids=ids,
                        evidence_sha256=digest(evidence),
                        question_sha256=digest(qa["question"]),
                        gold_evidence_paragraphs=len(ev_set),
                        source_split=split,
                    )
                )
        # All eligible questions retained; dev subset fixed by hash before any predictions.
        rows.sort(key=lambda r: digest("qa-content-20261011:" + r["key"]))
        assert rows and len({r["key"] for r in rows}) == len(rows)
        save(OUT / "data" / f"{split}.json", rows)
        sets[split] = {r["paper_id"] for r in rows}
        report[split] = dict(
            items=len(rows),
            papers=len(sets[split]),
            exclusions=dict(excluded),
            archive_sha256=sha(path),
            rows_sha256=sha(OUT / "data" / f"{split}.json"),
        )
    assert (
        not sets["train"] & sets["dev"]
        and not sets["train"] & sets["test"]
        and not sets["dev"] & sets["test"]
    )
    save(
        OUT / "data" / "MANIFEST.json",
        dict(
            time=now(),
            splits=report,
            dev_selection_panel="First128 SHA-ordered official development questions; frozen before predictions",
            input_scope="Oracle official evidence paragraphs; not retrieval or full-paper compression. Question is always visible to decoder; question arm encodes only that question.",
            test_history="Existing public QASPER official test; other project policies have evaluated this source. No claim of fresh documents or pretraining decontamination.",
        ),
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
