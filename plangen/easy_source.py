from __future__ import annotations

import argparse
import random
from pathlib import Path

from .schema import ByteTokenizer, write_jsonl_zst

GENRES = {
    "mystery": ["clue", "alibi", "letter", "lantern"],
    "voyage": ["harbor", "map", "storm", "island"],
    "academy": ["archive", "lecture", "riddle", "tower"],
}
NAMES = ["Ari", "Bea", "Cato", "Dara", "Eno", "Fia", "Galen", "Hale"]
ATTRS = ["role", "goal", "location", "secret"]
VALUES = ["keeper", "seeker", "north", "south", "promise", "debt", "key"]


def _cfg(cfg: dict, key: str, default):
    return cfg.get(key, default)


def _blocks_from_tokens(input_ids: list[int], block_size: int) -> list[dict]:
    return [
        {"block_id": i, "start": s, "end": min(s + block_size, len(input_ids))}
        for i, s in enumerate(range(0, len(input_ids), block_size))
    ]


def render_event_tuple(genre: str, entities: list[dict], z: int, rng: random.Random) -> dict:
    entity = entities[z % len(entities)]
    attr = ATTRS[(z + rng.randrange(len(ATTRS))) % len(ATTRS)]
    value = VALUES[(z * 3 + rng.randrange(len(VALUES))) % len(VALUES)]
    return {"genre": genre, "entity": entity["name"], "attribute": attr, "value": value, "state": z}


def lexicalize(event: dict, rng: random.Random, paraphrase_rate: float, filler_rate: float, contradiction: bool) -> str:
    verb = "kept" if rng.random() > paraphrase_rate else rng.choice(["guarded", "carried", "remembered"])
    value = event["value"]
    if contradiction:
        value = "not-" + value
    sentence = f"{event['entity']} {verb} the {event['attribute']} {value} during the {event['genre']}."
    if rng.random() < filler_rate:
        sentence += f" The {rng.choice(GENRES[event['genre']])} made everyone pause."
    return sentence


def generate_narrative_hmm(cfg: dict) -> list[dict]:
    rng = random.Random(_cfg(cfg, "seed", 2027))
    tokenizer = ByteTokenizer()
    num_docs = int(_cfg(cfg, "num_docs", 16))
    block_size = int(_cfg(cfg, "block_size", _cfg(cfg, "r", 32)))
    doc_len_dist = _cfg(cfg, "doc_len_dist", {"min_blocks": 4, "max_blocks": 8})
    records: list[dict] = []
    for doc_id in range(num_docs):
        genre = rng.choice(list(GENRES))
        n_entities = int(_cfg(cfg, "num_entities", 4))
        entities = [
            {"id": i, "name": NAMES[(doc_id + i) % len(NAMES)], "home": rng.choice(VALUES)}
            for i in range(n_entities)
        ]
        z = rng.randrange(max(2, n_entities))
        num_blocks = rng.randint(int(doc_len_dist.get("min_blocks", 4)), int(doc_len_dist.get("max_blocks", 8)))
        parts, gold_z, tuples, coref, contradictions = [], [], [], [], []
        last_mention: dict[str, int] = {}
        for i in range(num_blocks):
            if i:
                z = (z + rng.choice([-1, 0, 1, 2])) % max(2, n_entities + 2)
            event = render_event_tuple(genre, entities, z, rng)
            do_contra = rng.random() < float(_cfg(cfg, "contradiction_rate", 0.05))
            text = lexicalize(
                event,
                rng,
                float(_cfg(cfg, "paraphrase_noise", 0.1)),
                float(_cfg(cfg, "filler_rate", 0.15)),
                do_contra,
            )
            start_char = sum(len(p) + 1 for p in parts)
            parts.append(text)
            gold_z.append(z)
            tup = (event["entity"], event["attribute"], event["value"])
            tuples.append({"block": i, "tuple": tup})
            if event["entity"] in last_mention:
                coref.append({"entity": event["entity"], "antecedent_block": last_mention[event["entity"]], "mention_block": i})
            last_mention[event["entity"]] = i
            if do_contra:
                contradictions.append(
                    {"block": i, "span": [start_char, start_char + len(text)], "label": "attribute_negation", "tuple": tup}
                )
        doc = " ".join(parts)
        input_ids = tokenizer.encode(doc)
        records.append(
            {
                "text": doc,
                "input_ids": input_ids,
                "blocks": _blocks_from_tokens(input_ids, block_size),
                "gold_z": gold_z,
                "gold_entities": tuples,
                "gold_coref": coref,
                "gold_contradictions": contradictions,
                "meta": {"doc_id": doc_id, "genre": genre, "block_size": block_size, "source": "narrative_hmm"},
            }
        )
    return records



def build_easy_records(num_docs: int, seed: int, blocks_per_doc: int = 12, block_size: int = 32, states: int = 8, vocab: int = 256) -> list[dict]:
    del states
    rows = generate_narrative_hmm({"num_docs": num_docs, "seed": seed, "block_size": block_size, "doc_len_dist": {"min_blocks": blocks_per_doc, "max_blocks": blocks_per_doc}})
    for row in rows:
        row["tokens"] = list(row["input_ids"])
        row["block_states"] = list(row.get("gold_z", []))
        row["vocab_size"] = int(vocab)
        row["source"] = row.get("meta", {}).get("source", "narrative_hmm")
    return rows


def write_easy_corpus(out_dir: Path, num_docs: int, seed: int, blocks_per_doc: int, block_size: int) -> dict:
    rows = build_easy_records(num_docs, seed, blocks_per_doc=blocks_per_doc, block_size=block_size)
    from .io import split_rows, write_json, write_jsonl
    splits = split_rows(rows)
    for name, part in splits.items():
        write_jsonl(part, out_dir / f"{name}.jsonl")
    manifest = {"source": "narrative_hmm", "seed": seed, "num_docs": num_docs, "blocks_per_doc": blocks_per_doc, "block_size": block_size, "files": {k: f"{k}.jsonl" for k in splits}}
    write_json(manifest, out_dir / "manifest.json")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data/easy/train.jsonl.zst")
    parser.add_argument("--num-docs", type=int, default=32)
    parser.add_argument("--block-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=2027)
    args = parser.parse_args()
    records = generate_narrative_hmm({"num_docs": args.num_docs, "block_size": args.block_size, "seed": args.seed})
    out = write_jsonl_zst(records, Path(args.out))
    print(f"wrote {len(records)} records to {out}")


if __name__ == "__main__":
    main()
