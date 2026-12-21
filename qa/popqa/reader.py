"""Paired decoder adaptation on fixed public memories and exact full-text tokens."""

import contextlib
import math

import torch
import torch.nn.functional as F

from .modeling import NativeQA


class JournalLoRA(torch.nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.journal_A = torch.nn.Parameter(
            torch.empty(16, base.in_features, device=base.weight.device, dtype=torch.float32)
        )
        self.journal_B = torch.nn.Parameter(
            torch.zeros(base.out_features, 16, device=base.weight.device, dtype=torch.float32)
        )
        torch.nn.init.kaiming_uniform_(self.journal_A, a=math.sqrt(5))

    def forward(self, x):
        update = F.linear(F.linear(x.float(), self.journal_A), self.journal_B) * 2
        return self.base(x) + update.to(x.dtype)


class Reader(NativeQA):
    def __init__(self, architecture, arm="document", seed=112600, adapt=False):
        super().__init__(architecture, encoder=False)
        # Reader never encodes: cached public memories come from a separate model.
        # Keep encoder LoRA disabled THROUGH checkpoint recomputation in backward.
        if architecture == "icae":
            self.icae.icae.base_model.disable_adapter_layers()
        self.arm = arm
        self.zero_memory = False
        self.memory_delta = None
        self.parameters = {}
        if adapt:
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                torch.manual_seed(seed)
                torch.cuda.manual_seed_all(seed)
                for layer in self.model.model.layers:
                    for part, names in [
                        (layer.self_attn, ("q_proj", "k_proj", "v_proj", "o_proj")),
                        (layer.mlp, ("gate_proj", "up_proj", "down_proj")),
                    ]:
                        for name in names:
                            setattr(part, name, JournalLoRA(getattr(part, name)))
            self.parameters = {
                n: p
                for n, p in self.model.named_parameters()
                if n.endswith((".journal_A", ".journal_B"))
            }
            assert sum(p.numel() for p in self.parameters.values()) == 41943040
            if arm not in ("closed", "full"):
                self.memory_delta = torch.nn.Parameter(
                    torch.zeros(
                        1 if architecture == "xrag" else 256, 4096, device="cuda", dtype=torch.float32
                    )
                )
                self.parameters["memory_delta"] = self.memory_delta
            self.model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        self.frozen = {
            n: (p, int(p._version)) for n, p in self.model.named_parameters() if n not in self.parameters
        }

    @contextlib.contextmanager
    def decoder_context(self):
        if self.architecture == "icae":
            from peft.tuners.tuners_utils import BaseTunerLayer

            assert all(m.disable_adapters for m in self.model.modules() if isinstance(m, BaseTunerLayer))
        yield

    def prompt_embeddings(self, question, memory=None, full_text=None):
        if isinstance(full_text, dict):
            left = "[INST] Refer to the background document and answer the questions:\n\nBackground: "
            right = "\n\nQuestion: " + question.rstrip("?").strip() + "?\n [/INST] The answer is:"
            ids = (
                self.tokenizer(left, add_special_tokens=True).input_ids
                + full_text["token_ids"]
                + self.tokenizer(right, add_special_tokens=False).input_ids
            )
            return self.token_embeddings(ids)
        if memory is not None:
            memory = memory.to(device="cuda", dtype=torch.bfloat16)
            if self.memory_delta is not None:
                assert memory.shape == self.memory_delta.shape
                memory = memory + self.memory_delta.to(memory.dtype)
            if self.zero_memory:
                memory = memory * 0
        return super().prompt_embeddings(question, memory, full_text)

    def batch_loss(self, batch):
        sequences = []
        spans = []
        targets = []
        for row, memory, mode in batch:
            prefix = self.prompt_embeddings(
                row["question"],
                memory,
                {"token_ids": row["context_ids"][1:]} if mode == "full" else None,
            )
            ids = self.tokenizer(row["canonical"], add_special_tokens=False).input_ids + [
                self.tokenizer.eos_token_id
            ]
            sequences.append(torch.cat([prefix, self.token_embeddings(ids)], dim=1)[0])
            spans.append((prefix.shape[1] - 1, len(ids)))
            targets.append(torch.tensor(ids, device="cuda"))
        embeds = torch.nn.utils.rnn.pad_sequence(sequences, batch_first=True)
        lengths = torch.tensor([len(x) for x in sequences], device="cuda")
        mask = torch.arange(embeds.shape[1], device="cuda")[None, :] < lengths[:, None]
        with self.decoder_context():
            hidden = self.model.model(
                inputs_embeds=embeds, attention_mask=mask.long(), use_cache=False, return_dict=True
            ).last_hidden_state
            h = torch.cat([hidden[i, start : start + length] for i, (start, length) in enumerate(spans)])
            logits = F.linear(h, self.model.lm_head.weight[:32000]).float()
            losses = F.cross_entropy(logits, torch.cat(targets), reduction="none")
        offset = 0
        item_losses = []
        for ids in targets:
            item_losses.append(losses[offset : offset + len(ids)].mean())
            offset += len(ids)
        return torch.stack(item_losses).mean()

    def loss(self, question, answer, memory=None, full_text=None, include_eos=False):
        prefix = self.prompt_embeddings(question, memory, full_text)
        ids = self.tokenizer(answer, add_special_tokens=False).input_ids
        assert ids
        if include_eos:
            ids.append(self.tokenizer.eos_token_id)
        embeds = torch.cat([prefix, self.token_embeddings(ids)], dim=1)
        with self.decoder_context():
            hidden = self.model.model(
                inputs_embeds=embeds, use_cache=False, return_dict=True
            ).last_hidden_state[:, prefix.shape[1] - 1 : -1]
            logits = F.linear(hidden, self.model.lm_head.weight[:32000]).float()
            return F.cross_entropy(logits.reshape(-1, 32000), torch.tensor(ids, device="cuda"))

    @torch.no_grad()
    def generate(self, question, memory=None, full_text=None, max_tokens=64):
        embeds = self.prompt_embeddings(question, memory, full_text)
        self.last_prompt_tokens = embeds.shape[1]
        generated = []
        with self.decoder_context():
            result = self.model.model(inputs_embeds=embeds, use_cache=True, return_dict=True)
            for _ in range(max_tokens):
                logits = F.linear(result.last_hidden_state[:, -1], self.model.lm_head.weight[:32000])
                token = int(logits.float().argmax(-1))
                if token == self.tokenizer.eos_token_id:
                    break
                generated.append(token)
                if len(generated) < max_tokens:
                    result = self.model.model(
                        input_ids=torch.tensor([[token]], device="cuda"),
                        past_key_values=result.past_key_values,
                        use_cache=True,
                        return_dict=True,
                    )
        return self.tokenizer.decode(generated, skip_special_tokens=True).strip(), generated

    def check_frozen(self):
        assert all(
            int(p._version) == version and p.grad is None and not p.requires_grad
            for p, version in self.frozen.values()
        )
        assert all(p.dtype == torch.float32 for p in self.parameters.values())
        return dict(
            public_parameter_versions_unchanged=True,
            public_parameter_gradients_absent=True,
            trainable_parameters=sum(p.numel() for p in self.parameters.values()),
            trainable_dtype="float32",
        )
