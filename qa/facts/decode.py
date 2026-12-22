"""Greedy independent EOS, shared prefix prefill for the two forced color candidates."""

import torch, time
from torch.nn.functional import linear
from transformers import DynamicCache


def cache_index(cache, ids):
    c = DynamicCache()
    for i, (k, v) in enumerate(cache):
        c.update(k.index_select(0, ids), v.index_select(0, ids), i)
    return c


def logits(m, h):
    return linear(h.last_hidden_state[:, -1], m.model.lm_head.weight[:32000]).float()


def decode(m, prompts, choices):
    b = len(prompts)
    lengths = torch.tensor([x.shape[1] for x in prompts], device="cuda")
    n = max(x.shape[1] for x in prompts)
    emb = prompts[0].new_zeros(b, n, prompts[0].shape[-1])
    for i, x in enumerate(prompts):
        emb[i, -x.shape[1] :] = x[0]
    mask = (torch.arange(n, device="cuda")[None, :] >= n - lengths[:, None]).long()
    step = m.model.model
    h = step(
        inputs_embeds=emb,
        attention_mask=mask,
        position_ids=(mask.cumsum(1) - 1).clamp_min(0),
        past_key_values=DynamicCache(),
        use_cache=True,
        return_dict=True,
    )
    scores = logits(m, h)
    cache = h.past_key_values
    del h, emb
    margin = [None] * b
    if choices:
        lp = scores.log_softmax(-1)
        parts = []
        for j in (0, 1):
            cols = [pair[j] for pair in choices]
            assert all(1 <= len(u) <= 2 for u in cols)
            val = lp[torch.arange(b), [u[0] for u in cols]]
            ix = [k for k, u in enumerate(cols) if len(u) > 1]
            if ix:
                sub = torch.tensor(ix, device="cuda")
                mask2 = torch.cat([mask[sub], mask.new_ones(len(ix), 1)], dim=1)
                tmp = step(
                    input_ids=torch.tensor([[cols[k][0]] for k in ix], device="cuda"),
                    attention_mask=mask2,
                    position_ids=lengths[sub, None],
                    past_key_values=cache_index(cache, sub),
                    use_cache=True,
                    return_dict=True,
                )
                ll = logits(m, tmp).log_softmax(-1)
                val[sub] += ll[torch.arange(len(ix)), [cols[k][1] for k in ix]]
                del tmp
            parts.append(val)
        margin = (parts[0] - parts[1]).tolist()
    output = mask.new_full((b, 64), m.tokenizer.eos_token_id)
    active = torch.arange(b, device="cuda")
    for s in range(64):
        chosen = scores.argmax(-1)
        output[active, s] = chosen
        keep = torch.where(chosen != m.tokenizer.eos_token_id)[0]
        if not len(keep) or s == 63:
            break
        if len(keep) < len(active):
            cache = cache_index(cache, keep)
            mask = mask[keep]
            active = active[keep]
            chosen = chosen[keep]
        mask = torch.cat([mask, mask.new_ones(len(active), 1)], dim=1)
        h = step(
            input_ids=chosen[:, None],
            attention_mask=mask,
            position_ids=lengths[active, None] + s,
            past_key_values=cache,
            use_cache=True,
            return_dict=True,
        )
        scores = logits(m, h)
        cache = h.past_key_values
        del h
    out = []
    for tokens, delta in zip(output.tolist(), margin):
        if m.tokenizer.eos_token_id in tokens:
            tokens = tokens[: tokens.index(m.tokenizer.eos_token_id)]
        out.append(
            dict(
                tokens=tokens,
                answer=m.tokenizer.decode(tokens, skip_special_tokens=True).strip(),
                margin=delta,
            )
        )
    return out


@torch.inference_mode()
def run(m, values, mode, arm, rows, size, status):
    now = time.monotonic()
    fact = mode != "pop"
    color_ids = {
        c: m.tokenizer(c, add_special_tokens=False).input_ids
        for c in (
            "red",
            "blue",
            "green",
            "white",
            "black",
            "yellow",
            "orange",
            "purple",
        )
    }
    items = []
    for i, r in enumerate(rows):
        for j in range(2 if fact else 1):
            q = r["questions"][j] if fact else r["question"]
            tokens = (
                (r[mode][1:] if fact else r["ids"][1:-1]) if arm == "full" else None
            )
            length = (len(tokens) if tokens else 0) + len(
                m.tokenizer(q, add_special_tokens=False).input_ids
            )
            items.append((length, i, j, q, tokens))
    items.sort()
    results = []
    with m.decoder_context():
        for start in range(0, len(items), size):
            block = items[start : start + size]
            prompts = []
            labels = []
            for _, i, j, q, t in block:
                memory = None if arm == "full" else values[i]
                full = {"token_ids": t} if t else None
                prompts.append(m.prompt_embeddings(q, memory, full))
                if fact:
                    labels.append([color_ids[rows[i]["colors"][a]] for a in [j, 1 - j]])
            out = decode(m, prompts, labels)
            for (_, i, j, q, t), r in zip(block, out):
                r.update(index=i, person=j)
                results.append(r)
            if start == 0:
                _, idx, j, q, t = block[0]
                mem = values[idx] if arm != "full" else None
                text = {"token_ids": t} if t else None
                ans, ids = m.generate(q, mem, text)
                out[0]["singleton_check"] = dict(answer=ans, tokens=ids)
                print("independent check", ans, out[0]["answer"], flush=True)
                if fact:
                    other, own = [
                        float(m.loss(q, rows[idx]["colors"][a], mem, text))
                        * len(color_ids[rows[idx]["colors"][a]])
                        for a in (1 - j, j)
                    ]
                    out[0]["singleton_check"]["margin"] = other - own
                    print("margin", other - own, out[0]["margin"], flush=True)
            done = start + len(block)
            if start % (size * 5) == 0 or done == len(items):
                status(
                    phase="decoding",
                    done=done,
                    total=len(items),
                    seconds=time.monotonic() - now,
                    peak=torch.cuda.max_memory_allocated(),
                )
    return sorted(results, key=lambda r: (r["index"], r["person"]))
