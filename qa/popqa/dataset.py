from qa.core import RUN

"""Read-only access to frozen inputs and independently verified public memories."""
import json

from safetensors import safe_open

OUT = RUN / "popqa"


class Data:
    def __init__(self):
        self.rows = {r["index"]: r for r in json.loads((OUT / "data/encoder_inputs.json").read_text())}
        self.split = json.loads((OUT / "SPLIT.json").read_text())
        self.roles = (
            json.loads((OUT / "controls/ELIGIBLE_ROLES.json").read_text())["roles"]
            if (OUT / "controls/ELIGIBLE_ROLES.json").exists()
            else self.split["roles"]
        )

    def role(self, name):
        return [self.rows[i] for i in self.roles[name]]


class CacheBank:
    def __init__(self, architecture):
        self.index = {}
        self.tensors = {}
        for shard in range(4):
            folder = OUT / "cache" / f"{architecture}_{shard}"
            assert (folder / "COMPLETED.json").exists()
            for chunk in json.loads((folder / "INDEX.json").read_text()):
                path = chunk["path"]
                with safe_open(path, framework="pt", device="cpu") as f:
                    self.tensors[path] = {k: f.get_tensor(k) for k in f.keys()}
                for j, row in enumerate(chunk["items"]):
                    assert row["index"] not in self.index
                    self.index[row["index"]] = (path, j, row)

    def get(self, index, kind="document"):
        path, j, _ = self.index[index]
        return self.tensors[path][kind][j]

    def metadata(self, index):
        return self.index[index][2]


def model_memory(bank, row, arm, constant, donor_index=None):
    if arm in ("closed", "full"):
        return None
    if arm == "constant":
        return constant
    kind = "question" if arm == "question" else "document"
    index = donor_index if donor_index is not None else row["index"]
    result = bank.get(index, kind)
    if result.shape[0] == 128:
        result = result.repeat(2, 1)
    return result
