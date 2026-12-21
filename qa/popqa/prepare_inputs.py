"""Outcome-blind public-question audit and fixed encoder inputs, before partitioning."""

import csv
import hashlib
import json
import re
import traceback
import unicodedata

from transformers import AutoTokenizer

from qa.core import ASSETS, RUN, now, owned, save, sha

OUT = RUN / "popqa"


def normal(text):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold()))


def main():
    folder = OUT / "inputs"
    if (folder / "COMPLETED.json").exists():
        return
    with owned(folder):
        assert not (folder / "FAILED.json").exists()
        # Exact overlaps with our earlier QA inputs, indexed in the pinned retrieval file.
        overlaps = [13659, 13745, 13750, 13756, 13771, 13810, 13981, 14162, 14197, 14235]
        assert (
            sha(ASSETS / "raw/popqa.json")
            == "dc61cf012b6bf4c82677861a620299da2a613c54a7fa9333384f7ec212d9c455"
        )
        assert (
            sha(ASSETS / "raw/popQA.tsv")
            == "9a5227f41bff0e4c331d4a774d946b12f95307892b58f860a9606ef356e6089b"
        )
        raw = json.loads((ASSETS / "raw/popqa.json").read_text())
        gold = list(csv.DictReader((ASSETS / "raw/popQA.tsv").open(), delimiter="\t"))
        assert len(raw) == len(gold) == 14267
        tokenizer = AutoTokenizer.from_pretrained(
            str(ASSETS / "models/mistral-7b-instruct-v0.2"), use_fast=False, local_files_only=True
        )
        rows = []
        excluded = []
        mismatches = []
        for i, (retrieved, official) in enumerate(zip(raw, gold)):
            assert retrieved["test_id"] == i and retrieved["question"] == official["question"]
            aliases = json.loads(official["possible_answers"])
            assert aliases and all(isinstance(a, str) and a.strip() for a in aliases)
            if set(aliases) != set(retrieved["answer"]):
                mismatches.append(i)
            if i in overlaps:
                excluded.append(dict(index=i, reason="question_matches_prior_author_QA_input"))
                continue
            text = "\n\n".join(retrieved["passages"][:10])
            ids = tokenizer(text, add_special_tokens=True, truncation=True, max_length=1024).input_ids
            if len(ids) <= 512:
                excluded.append(dict(index=i, reason="fewer_than_513_context_tokens", tokens=len(ids)))
                continue
            # One canonical answer from the original fact; evaluation uses every official alias.
            canonical = official["obj"]
            assert canonical in aliases, (i, canonical)
            target = tokenizer(canonical, add_special_tokens=False).input_ids
            if len(target) > 64 or not target:
                excluded.append(dict(index=i, reason="canonical_target_outside_1_to_64_tokens"))
                continue
            question_ids = tokenizer(official["question"], add_special_tokens=True).input_ids
            assert len(question_ids) <= 512
            rows.append(
                dict(
                    index=i,
                    key="popqa:" + official["id"],
                    question=official["question"],
                    aliases=aliases,
                    canonical=canonical,
                    entity=official["s_uri"],
                    subject_title=official["s_wiki_title"],
                    relation=official["prop"],
                    popularity=int(official["s_pop"]),
                    context=text,
                    context_ids=ids,
                    context_tokens=len(ids),
                    target_ids=target,
                    context_sha256=hashlib.sha256(text.encode()).hexdigest(),
                    visible_ids_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                )
            )
            if i % 200 == 0:
                save(
                    folder / "progress.json",
                    dict(time=now(), processed=i, total=len(raw), eligible=len(rows)),
                )
        path = OUT / "data/encoder_inputs.json"
        save(path, rows)
        save(
            folder / "AUDIT.json",
            dict(
                time=now(),
                original_questions=len(raw),
                eligible=len(rows),
                excluded=excluded,
                official_alias_differences=mismatches,
                prior_question_overlap_indices=overlaps,
                old_exposure_scope="Recorded main-study TriviaQA/NQ-open/WebQuestions/QASPER/CoQA inputs; not a claim of absent pretraining or complete historical text exposure.",
                grouping="Final source-page/entity/question split follows corpus mapping; this file assigns no outcomes or final split.",
            ),
        )
        save(
            folder / "COMPLETED.json",
            dict(
                time=now(),
                status="fixed_encoder_inputs_ready_no_QA_outcomes",
                questions=len(rows),
                input_sha256=sha(path),
                audit_sha256=sha(folder / "AUDIT.json"),
            ),
        )


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        save(OUT / "inputs/FAILED.json", dict(time=now(), error=traceback.format_exc()))
        raise
