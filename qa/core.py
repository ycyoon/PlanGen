"""Paths and output integrity checks for the QA experiments."""

import fcntl
import hashlib
import json
import os
import time
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = Path(os.environ.get("PLANGEN_QA", ROOT / "runs/qa")).expanduser().resolve()
ASSETS = RUN / "assets"
VENDOR = RUN / "external"
OLD_MODELS = ASSETS / "models"


def model_dir(name):
    return OLD_MODELS / name.replace("/", "--")


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def identity():
    return dict(pid=os.getpid())


def read(path):
    return json.loads(Path(path).read_text())


def lines(path):
    with Path(path).open() as src:
        for line in src:
            yield json.loads(line)


def save(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


@contextmanager
def owned(folder):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def freeze(path, files):
    checks = {str(p.resolve()): sha(p) for p in sorted(files)}
    if path.exists():
        if read(path)["files"] != checks:
            raise RuntimeError(f"Changed inputs or code for {path}. Use a fresh run directory.")
    else:
        save(path, dict(files=checks))


def sources():
    return sorted((ROOT / "qa").rglob("*.py"))
