"""Question-only baseline with a short-answer instruction."""

import json
import statistics

from qa.core import lines, owned, save
from qa.xrag.native import adjust_prompt

from .common import OUT
from .experiment import Predictor, metrics, prompt, rows


def main():
    p = Predictor()
    data = rows("test")
    ref = list(lines(OUT / "jobs/reference--test/closed.jsonl"))
    assert len(data) == len(ref) == 979 and [r["key"] for r in ref] == [r["key"] for r in data]
    for i in range(5):
        assert p.generate(data[i], mode="closed")[1] == ref[i]["prediction_ids"], (
            "Check the decoder and tokenizer versions."
        )
    dest = OUT / "short"
    with owned(dest):
        answers = dest / "answers.jsonl"
        records = list(lines(answers)) if answers.exists() else []
        assert [r["key"] for r in records] == [r["key"] for r in data[: len(records)]]
        with answers.open("a", buffering=1) as f:
            for i in range(len(records), len(data)):
                r = data[i]
                text = adjust_prompt(prompt(r, "closed"), "short")
                p.prompt_cache[r["key"], "closed"] = p.tok(text, add_special_tokens=True).input_ids
                pred, ids = p.generate(r, mode="closed")
                truncated = p.tok.decode(ids[:16], skip_special_tokens=True).strip()
                rec = dict(
                    index=i,
                    key=r["key"],
                    paper_id=r["paper_id"],
                    prompt=text,
                    answer=pred,
                    ids=ids,
                    length=len(ids),
                    **metrics(pred, r["aliases"]),
                    f16=metrics(truncated, r["aliases"])["f1"],
                )
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                records.append(rec)
        save(
            dest / "summary.json",
            {k: statistics.mean(r[k] for r in records) for k in ("f1", "em", "length", "f16")},
        )


if __name__ == "__main__":
    main()
