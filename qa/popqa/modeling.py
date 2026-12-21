"""Native QA interfaces; no changes to the vendored scientific implementations."""

import contextlib
import sys

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import AutoTokenizer

from qa.core import ASSETS, OLD_MODELS, VENDOR


class NativeQA:
    def __init__(self, architecture, encoder=True):
        self.architecture = architecture
        self.encoder = None
        if architecture == "xrag":
            vendor = VENDOR / "xRAG/src/model"
            sys.path.insert(0, str(vendor / "xMistral"))
            from modeling_xmistral import XMistralForCausalLM

            path = str(OLD_MODELS / "Hannibal046--xrag-7b")
            self.tokenizer = AutoTokenizer.from_pretrained(
                path, local_files_only=True, use_fast=False, add_eos_token=False
            )
            self.model = (
                XMistralForCausalLM.from_pretrained(
                    path, torch_dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
                )
                .cuda()
                .eval()
            )
            self.xid = self.tokenizer.convert_tokens_to_ids("<xRAG>")
            self.model.set_xrag_token_id(self.xid)
            if encoder:
                sys.path.insert(0, str(vendor / "SFR"))
                from modeling_sfr import SFR

                path = str(OLD_MODELS / "Salesforce--SFR-Embedding-Mistral")
                self.encoder_tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
                self.encoder = (
                    SFR.from_pretrained(
                        path,
                        torch_dtype=torch.bfloat16,
                        attn_implementation="sdpa",
                        local_files_only=True,
                    )
                    .cuda()
                    .eval()
                )
                self.encoder.requires_grad_(False)
        elif architecture == "icae":
            import transformers
            from peft import LoraConfig

            sys.path.insert(0, str(VENDOR / "icae/code/icae_v2"))
            from modeling_icae_multi_span import ICAE, ModelArguments, TrainingArguments

            original = transformers.AutoModelForCausalLM.from_pretrained

            def compatible(*args, **kwargs):
                kwargs.pop("use_flash_attention_2", None)
                kwargs.pop("resume_download", None)
                kwargs.update(attn_implementation="sdpa", local_files_only=True)
                return original(*args, **kwargs)

            transformers.AutoModelForCausalLM.from_pretrained = staticmethod(compatible)
            try:
                self.icae = ICAE(
                    ModelArguments(
                        model_name_or_path=str(ASSETS / "models/mistral-7b-instruct-v0.2"),
                        train=False,
                        lora_r=512,
                        lora_dropout=0,
                    ),
                    TrainingArguments(
                        output_dir=str(ASSETS / "unused"),
                        bf16=True,
                        model_max_length=5120,
                        fixed_mem_size=128,
                        mean_compression_rate=4,
                        report_to=[],
                    ),
                    LoraConfig(r=512, lora_alpha=32, lora_dropout=0, bias="none", task_type="CAUSAL_LM"),
                )
            finally:
                transformers.AutoModelForCausalLM.from_pretrained = original
            weights = load_file(str(ASSETS / "models/icae-qa/mistral_7b_ft_icae.safetensors"))
            missing, unexpected = self.icae.load_state_dict(weights, strict=False)
            assert not unexpected, unexpected
            assert not any("lora_" in name or "memory_token_embed" in name for name in missing), missing
            self.checkpoint_load = dict(
                tensors=len(weights), missing_frozen_base_tensors=len(missing), unexpected=unexpected
            )
            del weights
            self.icae.cuda().eval().requires_grad_(False)
            self.model = self.icae.icae.get_base_model()
            self.tokenizer = self.icae.tokenizer
            self.encoder_tokenizer = self.tokenizer
        else:
            raise ValueError(architecture)
        self.model.requires_grad_(False)
        self.model.eval()

    def decoder_context(self):
        return (
            self.icae.icae.disable_adapter() if self.architecture == "icae" else contextlib.nullcontext()
        )

    @torch.no_grad()
    def encode(self, text, limit=1024):
        tokens = self.encoder_tokenizer(
            text, truncation=True, max_length=limit, add_special_tokens=True, return_tensors="pt"
        )
        ids = tokens.input_ids[0].tolist()
        return self.encode_token_ids(ids), ids

    @torch.no_grad()
    def encode_token_ids(self, token_ids):
        ids = torch.tensor([token_ids], dtype=torch.long, device="cuda")
        if self.architecture == "xrag":
            assert self.encoder is not None
            vector = self.encoder.get_doc_embedding(input_ids=ids, attention_mask=torch.ones_like(ids))
            self.last_encoder_vector = vector.detach().cpu().contiguous()
            memory = self.model.projector(vector)
        else:
            memory = self.icae._compress(ids).to(device="cuda", dtype=torch.bfloat16)
        assert memory.ndim == 2 and memory.shape[1] == 4096 and torch.isfinite(memory).all()
        return memory.detach().cpu().contiguous()

    def token_embeddings(self, ids):
        ids = torch.tensor([ids], device="cuda", dtype=torch.long)
        return (
            self.icae.tokens_to_embeddings(ids)
            if self.architecture == "icae"
            else self.model.model.embed_tokens(ids)
        )

    def prompt_embeddings(self, question, memory=None, full_text=None):
        if memory is not None and self.architecture == "icae":
            # Exactly the three-part template of official fine_tuned_inference.py.
            left = self.token_embeddings([1, 733, 16289, 28793])
            ids = self.tokenizer(question, add_special_tokens=False).input_ids
            right = self.token_embeddings([self.icae.ft_token_id] + ids + [733, 28748, 16289, 28793])
            return torch.cat([left, memory.to(left).unsqueeze(0), right], dim=1)
        if memory is None and full_text is None:
            text = "Answer the questions:\n\nQuestion: " + question.rstrip("?").strip() + "?\n"
        else:
            background = "<xRAG>" if memory is not None else full_text
            text = (
                "Refer to the background document and answer the questions:\n\nBackground: "
                + background
                + "\n\nQuestion: "
                + question.rstrip("?").strip()
                + "?\n"
            )
        ids = self.tokenizer(
            "[INST] " + text + " [/INST] The answer is:", add_special_tokens=True
        ).input_ids
        embeds = self.token_embeddings(ids)
        if memory is not None:
            assert self.architecture == "xrag" and memory.shape == (1, 4096) and ids.count(self.xid) == 1
            embeds = embeds.clone()
            embeds[:, ids.index(self.xid), :] = memory.to(embeds)
        return embeds

    @torch.no_grad()
    def generate(self, question, memory=None, full_text=None, max_tokens=64):
        embeds = self.prompt_embeddings(question, memory, full_text)
        generated = []
        with self.decoder_context():
            result = self.model.model(inputs_embeds=embeds, use_cache=True, return_dict=True)
            for _ in range(max_tokens):
                logits = self.model.lm_head(result.last_hidden_state[:, -1])
                if self.architecture == "icae":
                    logits = logits[:, : self.icae.vocab_size - 1]
                token = int(logits.float().argmax(-1))
                if token == self.tokenizer.eos_token_id:
                    break
                generated.append(token)
                result = self.model.model(
                    input_ids=torch.tensor([[token]], device="cuda"),
                    past_key_values=result.past_key_values,
                    use_cache=True,
                    return_dict=True,
                )
        return self.tokenizer.decode(generated, skip_special_tokens=True).strip(), generated

    def loss(self, question, answer, memory=None, full_text=None, include_eos=False):
        prompt = self.prompt_embeddings(question, memory, full_text)
        target = self.tokenizer(answer, add_special_tokens=False).input_ids
        assert target, "Empty canonical answer"
        if include_eos:
            target = target + [self.tokenizer.eos_token_id]
        n = prompt.shape[1]
        embeds = torch.cat([prompt, self.token_embeddings(target)], dim=1)
        with self.decoder_context():
            hidden = self.model.model(
                inputs_embeds=embeds, use_cache=False, return_dict=True
            ).last_hidden_state[:, n - 1 : -1]
            logits = self.model.lm_head(hidden).float()
            if self.architecture == "icae":
                logits = logits[:, :, : self.icae.vocab_size - 1]
            return F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]), torch.tensor(target, device="cuda")
            )
