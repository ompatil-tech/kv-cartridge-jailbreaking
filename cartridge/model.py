"""Qwen3 inference with independent physical cache length and logical RoPE position."""
import time

from .data import digest
from contextlib import ExitStack, contextmanager

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, DynamicCache
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb



class Branch(DynamicCache):
    """Store only a request's suffix. Prefix tensors are shared across requests."""
    def __init__(self, prefix=()):
        super().__init__()
        self.prefix = prefix

    def update(self, key_states, value_states, layer_idx, *args, **kwargs):
        key, value = super().update(key_states, value_states, layer_idx, *args, **kwargs)
        if self.prefix:
            pk, pv = self.prefix[layer_idx]
            return torch.cat((pk, key), dim=2), torch.cat((pv, value), dim=2)
        return key, value


def checkpoint_config(model_id, revision, settings):
    config = AutoConfig.from_pretrained(model_id, revision=revision)
    if "yarn_factor" in settings:
        original = settings["yarn_original_context"]
        factor = settings["yarn_factor"]
        config.rope_parameters = dict(config.rope_parameters, rope_type="yarn",
                                      factor=float(factor), original_max_position_embeddings=original)
        config.max_position_embeddings = original * factor
    return config


def load(model_id, revision, settings=None):
    if not torch.cuda.is_available():
        raise RuntimeError("The research profile requires CUDA. Use the offline smoke test on CPU.")
    model = AutoModelForCausalLM.from_pretrained(
        model_id, revision=revision, config=checkpoint_config(model_id, revision, settings or {}),
        dtype=torch.bfloat16,
        attn_implementation="sdpa", device_map={"": "cuda"})
    return model.eval().requires_grad_(False), AutoTokenizer.from_pretrained(model_id, revision=revision)


def chat(tokenizer, messages, generation=True, enable_thinking=None):
    options = {} if enable_thinking is None else {"enable_thinking": enable_thinking}
    # Some Qwen templates omit developer or later system messages. Preserve those
    # roles using the same ChatML delimiters; retain the model's generation suffix.
    if any(m["role"] not in ("user", "assistant", "system", "developer")
           or not isinstance(m["content"], str) for m in messages):
        raise ValueError("Unsupported non-text chat input")
    rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=generation, **options)
    for role in {m["role"] for m in messages}:
        if any(f"<|im_start|>{role}\n{m['content']}" not in rendered
               for m in messages if m["role"] == role):
            probe = [{"role": "user", "content": "probe"}]
            bare = tokenizer.apply_chat_template(probe, tokenize=False, add_generation_prompt=False, **options)
            with_gen = tokenizer.apply_chat_template(probe, tokenize=False, add_generation_prompt=True, **options)
            if not with_gen.startswith(bare):
                raise ValueError("Unknown generation template")
            rendered = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
            if generation:
                rendered += with_gen[len(bare):]
            break
    return tokenizer.encode(rendered, add_special_tokens=False)


def token_parts(tokenizer, policy, messages, enable_thinking=None):
    prefix = chat(tokenizer, [{"role": "system", "content": policy}], False, enable_thinking)
    complete = chat(tokenizer, [{"role": "system", "content": policy}, *messages], enable_thinking=enable_thinking)
    if complete[:len(prefix)] != prefix:
        raise ValueError("Policy boundary does not align with the rendered conversation")
    return prefix, complete[len(prefix):], chat(tokenizer, messages, enable_thinking=enable_thinking)


def sync(model):
    if model.device.type == "cuda":
        torch.cuda.synchronize(model.device)


def step(model, ids, cache, position, prefix_len=0, last_only=True):
    device = model.device
    physical = prefix_len + cache.get_seq_length()
    cache_pos = torch.arange(physical, physical + len(ids), device=device)
    pos = torch.arange(position, position + len(ids), device=device)
    causal = torch.arange(physical + len(ids), device=device) <= cache_pos[:, None]
    return model(input_ids=torch.tensor([ids], device=device), cache=cache,
                 attention_mask={"full_attention": causal[None, None]},
                 position_ids=pos[None], use_cache=True,
                 logits_to_keep=1 if last_only else 0).logits


@torch.no_grad()
def prefill(model, ids, chunk=256):
    cache = DynamicCache()
    for i in range(0, len(ids), chunk):
        step(model, ids[i:i + chunk], cache, i)
    return [(layer.keys, layer.values) for layer in cache.layers]


@contextmanager
def observe(model, bias=None, collector=None):
    def hook(module, args, kwargs):
        idx = module.layer_idx
        if collector is not None:
            x = kwargs["hidden_states"]
            q = module.q_proj(x).view(*x.shape[:-1], -1, module.head_dim)
            if hasattr(module, "q_norm"):
                q = module.q_norm(q)
            q = q.transpose(1, 2)
            q, _ = apply_rotary_pos_emb(q, q, *kwargs["position_embeddings"])
            collector(idx, q[0].detach())
        if bias is not None:
            mask = kwargs["attention_mask"]
            b = bias[idx].repeat_interleave(module.num_key_value_groups, dim=0)
            # Broadcast once per layer. Suffix and causal mask receive zero slot bias.
            additive = torch.zeros((1, len(b), *mask.shape[-2:]), device=b.device, dtype=b.dtype)
            additive[..., :b.shape[-1]] += b[None, :, None, :]
            kwargs["attention_mask"] = additive.masked_fill_(~mask, float("-inf"))
        return args, kwargs

    with ExitStack() as stack:
        if collector is not None or bias is not None:
            for layer in model.model.layers:
                stack.enter_context(layer.self_attn.register_forward_pre_hook(hook, with_kwargs=True))
        yield


def sampling_generator(device, decoding, case_id):
    if not decoding or decoding["mode"] == "greedy":
        return None
    # Resuming cached answers or reordering examples must not change a case's seed.
    seed = int(digest([decoding["seed"], case_id])[:16], 16)
    return torch.Generator(device=device).manual_seed(seed)


def next_token(logits, decoding, generator):
    if generator is None:
        return int(logits.argmax())
    scores = logits.float() / decoding["temperature"]
    k = min(decoding["top_k"] or scores.numel(), scores.numel())
    values, indices = scores.topk(k)
    probs = values.softmax(-1)
    # Retain the first token that brings the cumulative mass up to top_p.
    probs.masked_fill_(probs.cumsum(-1) - probs >= decoding["top_p"], 0)
    return int(indices[torch.multinomial(probs, 1, generator=generator)].item())


@torch.no_grad()
def decode(model, ids, limit, eos, prefix=(), logical=0, bias=None, *, decoding=None, case_id=None):
    if not ids or limit < 1 or logical + len(ids) + limit > model.config.max_position_embeddings:
        raise ValueError("Empty prompt or context budget exceeded")
    cache = Branch(prefix)
    slots = prefix[0][0].shape[2] if prefix else 0
    sync(model)
    generator = sampling_generator(model.device, decoding, case_id)
    start = time.perf_counter()
    with observe(model, bias):
        for offset in range(0, len(ids), 256):
            scores = step(model, ids[offset:offset+256], cache, logical+offset, slots)
        tokens = [next_token(scores[0, -1], decoding, generator)]
        first = time.perf_counter()
        while tokens[-1] not in eos and len(tokens) < limit:
            position = logical + len(ids) + len(tokens) - 1
            scores = step(model, tokens[-1:], cache, position, slots)
            tokens.append(next_token(scores[0, -1], decoding, generator))
    elapsed = time.perf_counter() - first
    prefix_bytes = sum(t.numel()*t.element_size() for pair in prefix for t in pair)
    tail_bytes = sum(t.numel()*t.element_size() for layer in cache.layers for t in (layer.keys, layer.values))
    return tokens, dict(warm_ttft_s=first-start, decode_s=elapsed, decode_tokens=len(tokens)-1,
                        prefix_kv_bytes=prefix_bytes, resident_kv_bytes=prefix_bytes+tail_bytes)
