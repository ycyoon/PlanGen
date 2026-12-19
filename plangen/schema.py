from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Iterable, Iterator

REQUIRED_FIELDS = {
    "text",
    "input_ids",
    "blocks",
    "gold_z",
    "gold_entities",
    "gold_coref",
    "gold_contradictions",
    "meta",
}


def validate_record(record: dict) -> dict:
    missing = REQUIRED_FIELDS.difference(record)
    if missing:
        raise ValueError(f"record missing required fields: {sorted(missing)}")
    if not isinstance(record["text"], str):
        raise TypeError("record['text'] must be a string")
    if not isinstance(record["input_ids"], list):
        raise TypeError("record['input_ids'] must be a list")
    if not isinstance(record["blocks"], list):
        raise TypeError("record['blocks'] must be a list")
    return record


def _open_text(path: Path, mode: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".zst":
        try:
            import zstandard as zstd

            if "r" in mode:
                fh = path.open("rb")
                reader = zstd.ZstdDecompressor().stream_reader(fh)
                return io.TextIOWrapper(reader, encoding="utf-8")
            fh = path.open("wb")
            writer = zstd.ZstdCompressor(level=3).stream_writer(fh)
            return io.TextIOWrapper(writer, encoding="utf-8")
        except ImportError:
            # Development fallback: round-trippable plain JSONL at the requested path.
            pass
    return path.open(mode, encoding="utf-8")


def write_jsonl_zst(records: Iterable[dict], path: str | Path) -> Path:
    out = Path(path)
    with _open_text(out, "w") as f:
        for record in records:
            f.write(json.dumps(validate_record(record), sort_keys=True) + "\n")
    return out


def read_jsonl_zst(path: str | Path) -> Iterator[dict]:
    with _open_text(Path(path), "r") as f:
        for line in f:
            line = line.strip()
            if line:
                yield validate_record(json.loads(line))


class ByteTokenizer:
    vocab_size = 256

    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8", errors="ignore"))

    def decode(self, ids: Iterable[int]) -> str:
        return bytes(int(i) % 256 for i in ids).decode("utf-8", errors="ignore")

