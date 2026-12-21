import hashlib
import json
import re
import string
import unicodedata

from qa.core import ROOT, RUN, model_dir, read, sha

OUT = RUN / "likelihood"
MODEL = model_dir("Hannibal046/xrag-7b")
ENCODER = model_dir("Salesforce/SFR-Embedding-Mistral")
DATASETS = {"triviaqa": 11313, "nq_open": 3610, "webqa": 2032}
CONDITIONS = (
    "closed",
    "zero",
    "question",
    "document",
    "old1",
    "old2",
    "old3",
    "excluded1",
    "excluded2",
    "excluded3",
)
SEED = 20261125
SHARDS = 8


def panel_path(dataset):
    return RUN / "xrag/data" / (dataset + ".json")


def normalize(text, punctuation_as_space=False):
    text = unicodedata.normalize("NFD", text).lower()
    text = "".join((" " if punctuation_as_space else "") if c in string.punctuation else c for c in text)
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def alias_present(aliases, passage):
    # Match the released DPR-style rule plus a conservative SQuAD-style rule.
    import regex

    pattern = r"[\p{L}\p{N}\p{M}]+|[^\p{Z}\p{C}]"
    tokens = regex.findall(pattern, unicodedata.normalize("NFD", passage).lower())
    simple = [" " + normalize(passage, flag) + " " for flag in (False, True)]
    for alias in aliases:
        a = regex.findall(pattern, unicodedata.normalize("NFD", alias).lower())
        if not a:
            raise ValueError("Empty official answer alias")
        if any(tokens[i : i + len(a)] == a for i in range(len(tokens) - len(a) + 1)):
            return True
        for flag, text in zip((False, True), simple):
            normalized = normalize(alias, flag)
            if normalized and " " + normalized + " " in text:
                return True
    return False


def jobs():
    return {
        f"{dataset}--{shard:02d}": {"dataset": dataset, "shard": shard}
        for dataset in DATASETS
        for shard in range(SHARDS)
    }


def verify_sources():
    freeze = read(OUT / "SOURCE_MANIFEST.json")
    for rel, expected in freeze["files"].items():
        assert sha(ROOT / rel) == expected, ("Scientific source changed", rel)
    return sha(OUT / "SOURCE_MANIFEST.json")


def verify_inputs():
    for rel, expected in read(OUT / "INPUTS.json")["files"].items():
        assert sha(ROOT / rel) == expected, ("Input changed", rel)
    return sha(OUT / "INPUTS.json")


def digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()
