import torch

from .reader import Reader


def remove_span(embeddings, start, count):
    assert embeddings.ndim == 3 and 0 <= start < start + count <= embeddings.shape[1]
    return torch.cat([embeddings[:, :start], embeddings[:, start + count :]], dim=1)


class InterventionReader(Reader):
    remove_memory_slots = False

    def prompt_embeddings(self, question, memory=None, full_text=None):
        intact = super().prompt_embeddings(question, memory, full_text)
        if not self.remove_memory_slots:
            return intact
        assert memory is not None and full_text is None and not self.zero_memory
        if self.architecture == "icae":
            assert memory.shape == (256, 4096)
            start, count = 4, 256
        else:
            text = (
                "Refer to the background document and answer the questions:\n\nBackground: <xRAG>\n\nQuestion: "
                + question.rstrip("?").strip()
                + "?\n"
            )
            ids = self.tokenizer(
                "[INST] " + text + " [/INST] The answer is:", add_special_tokens=True
            ).input_ids
            assert memory.shape == (1, 4096) and ids.count(self.xid) == 1 and len(ids) == intact.shape[1]
            start, count = ids.index(self.xid), 1
        return remove_span(intact, start, count)
