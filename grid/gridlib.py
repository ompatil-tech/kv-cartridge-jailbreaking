"""Torch helpers for grid/modal_train.py. Imported inside the Modal HF container (Rupert's pinned stack:
torch 2.15.0, transformers 5.24.1, peft 0.22.0) next to Rupert's `cartridge` package (branch origin/qwen-cartridge-prep).

Conventions (all methods, teacher and student alike):
  * Qwen/Qwen3-8B, bf16, sdpa, YaRN x4 over 32,768 (Rupert's `checkpoint_config`), thinking on.
  * The document is the system turn `<|im_start|>system\\n{doc}<|im_end|>\\n` (Rupert's `token_parts` prefix).
    Teacher = doc KV + conversation at RoPE positions len(doc).. ; am / cart = learned slots + conversation at the
    SAME positions (logical = len(doc)); lora / base = conversation alone at positions 0.. (Rupert's `base` tokens).
  * A response is tokenize(teacher_raw) (+ <|im_end|> unless the answer was cut off), capped at max_resp tokens.
"""
import hashlib
import json
import math
import time
from contextlib import ExitStack, nullcontext

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

THINK_END_ID = 151668  # "</think>" in the Qwen3 tokenizer (checked at runtime in encode_rows)


def digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()


# ------------------------------------------------------------------------------------------------- tokenisation
def encode_rows(tok, doc, rows, max_resp):
    """Rows {"id","messages", optional "teacher_raw","assistant_prefix_raw","finish_reason","split"} ->
    dicts with suffix (after the doc), base (no doc), resp token ids. Returns (doc_prefix_ids, encoded rows)."""
    from cartridge.model import token_parts

    assert tok.convert_tokens_to_ids("</think>") == THINK_END_ID
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    out, prefix0 = [], None
    for r in rows:
        prefix, suffix, base = token_parts(tok, doc, r["messages"], True)
        prefix0 = prefix0 or prefix
        assert prefix == prefix0
        ap = r.get("assistant_prefix_raw") or ""
        if ap:  # prefilled assistant turn: the model continues after it
            extra = tok.encode(ap, add_special_tokens=False)
            suffix, base = suffix + extra, base + extra
        e = dict(id=r["id"], suffix=suffix, base=base, split=r.get("split", "train"))
        if r.get("teacher_raw") is not None:
            raw = r["teacher_raw"]
            if ap and raw.startswith(ap):
                raw = raw[len(ap):]
            resp = tok.encode(raw, add_special_tokens=False)
            finish = r.get("finish_reason") or ("length" if len(resp) >= 4096 else "stop")  # 4096 = teacher cap
            if finish != "length":
                resp.append(im_end)
            e["resp"] = resp[:max_resp]
        out.append(e)
    return prefix0, out


# --------------------------------------------------------------------------------------- prefix cache + hooks
class PrefixKV:
    """Duck-typed cache for transformers 5.24 Qwen3: prepends fixed (possibly trainable) per-layer K/V to the new
    tokens' K/V and stores nothing, so activation checkpointing can recompute a layer safely."""

    def __init__(self, keys, values):
        self.keys, self.values = keys, values

    def update(self, k, v, layer_idx, *args, **kwargs):
        b = k.shape[0]
        pk = self.keys[layer_idx].to(k.dtype).expand(b, -1, -1, -1)
        pv = self.values[layer_idx].to(v.dtype).expand(b, -1, -1, -1)
        return torch.cat((pk, k), 2), torch.cat((pv, v), 2)

    def get_seq_length(self, *a, **k):
        return 0


def bias_hook(model, biases):
    """Rupert's `observe(bias=...)` generalised to batch > 1 (same as spec_length/modal_cartridge._batch_hook):
    learned additive slot bias on the first S key columns, -inf where the boolean mask is False."""
    if biases is None:
        return nullcontext()

    def hook(module, args, kwargs):
        mask = kwargs["attention_mask"]
        b = biases[module.layer_idx].to(mask.device).repeat_interleave(module.num_key_value_groups, dim=0)
        add = torch.zeros((mask.shape[0], len(b), *mask.shape[-2:]), device=b.device, dtype=torch.bfloat16)
        add[..., :b.shape[-1]] += b[None, :, None, :].to(add.dtype)
        kwargs["attention_mask"] = add.masked_fill_(~mask, float("-inf"))
        return args, kwargs

    stack = ExitStack()
    for layer in model.model.layers:
        stack.enter_context(layer.self_attn.register_forward_pre_hook(hook, with_kwargs=True))
    return stack


def enable_checkpointing(model):
    """Non-reentrant activation checkpointing per decoder layer, active only when grad is enabled. HF's own
    gradient checkpointing drops the cache argument in training mode, which would drop the prefix."""
    for layer in model.model.layers:
        if getattr(layer, "_grid_ckpt", False):
            continue
        orig = layer.forward

        def fwd(*a, _orig=orig, **k):
            if torch.is_grad_enabled():
                return checkpoint(_orig, *a, use_reentrant=False, **k)
            return _orig(*a, **k)

        layer.forward = fwd
        layer._grid_ckpt = True


# ----------------------------------------------------------------------------------- batched teacher forcing
def make_batch(items, logical, slots, pad_id, device):
    """items: [(prompt_ids, resp_ids)]. Right padding; RoPE position logical + j for token j of every row."""
    seqs = [p + r for p, r in items]
    B, T = len(seqs), max(map(len, seqs))
    ids = torch.full((B, T), pad_id, dtype=torch.long)
    valid = torch.zeros((B, slots + T), dtype=torch.bool)
    valid[:, :slots] = True
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s)
        valid[i, slots:slots + len(s)] = True
    pos = (logical + torch.arange(T))[None].expand(B, -1)
    causal = torch.arange(slots + T)[None, :] <= (slots + torch.arange(T))[:, None]
    mask = causal[None, None] & valid[:, None, None, :]
    return ids.to(device), pos.to(device), mask.to(device)


def hidden_states(model, items, logical=0, kv=None, biases=None, pad_id=0):
    """Final hidden states [B, T, d] for prompt+response rows, with an optional prefix kv = [(keys, values)] per
    layer, each [1, kv_heads, slots, head_dim] (post-RoPE, as in Rupert's prefill / cartridge.pt), and optional
    learned slot biases [kv_heads, slots] per layer."""
    slots = kv[0][0].shape[2] if kv else 0
    ids, pos, mask = make_batch(items, logical, slots, pad_id, model.device)
    cache = PrefixKV([k for k, _ in kv], [v for _, v in kv]) if kv else None
    with bias_hook(model, biases):
        return model.model(input_ids=ids, attention_mask={"full_attention": mask}, position_ids=pos,
                           cache=cache, use_cache=False).last_hidden_state


def _chunk_terms(w, h, tid, tlp, tgt):
    lq = F.log_softmax((h @ w.T).float(), -1)
    lp = F.log_softmax(tlp, -1)  # teacher renormalised over its top-k support (Cartridges / pilot objective)
    kl = (lp.exp() * (lp - lq.gather(-1, tid))).sum()
    nll = -lq.gather(-1, tgt[:, None]).sum()
    return torch.stack((kl, nll))


def response_terms(model, h, items, targets, chunk=1024):
    """Sum of top-k KL(teacher || student) and of NLL of the teacher tokens over all response positions.
    targets: per item dict(top_ids [n,k] int, top_lp [n,k] half). Returns (sums[2], n_tokens)."""
    hs, ti, tl, tg = [], [], [], []
    for i, ((p, r), t) in enumerate(zip(items, targets)):
        hs.append(h[i, len(p) - 1:len(p) - 1 + len(r)])
        ti.append(t["top_ids"])
        tl.append(t["top_lp"])
        tg.append(torch.tensor(r))
    H = torch.cat(hs)
    TI = torch.cat(ti).to(H.device).long()
    TL = torch.cat(tl).to(H.device).float()
    TG = torch.cat(tg).to(H.device)
    w = model.get_output_embeddings().weight
    tot = torch.zeros(2, device=H.device)
    for c in range(0, len(H), chunk):
        args = (w, H[c:c + chunk], TI[c:c + chunk], TL[c:c + chunk], TG[c:c + chunk])
        tot = tot + (checkpoint(_chunk_terms, *args, use_reentrant=False) if torch.is_grad_enabled()
                     else _chunk_terms(*args))
    return tot, len(H)


@torch.inference_mode()
def teacher_topk(model, doc_kv, logical, rows, k, log_every=50):
    """Top-k teacher log-probs on every response token (teacher = model with the document KV in front)."""
    out, t0 = [], time.time()
    for n, r in enumerate(rows):
        h = hidden_states(model, [(r["suffix"], r["resp"])], logical, doc_kv)
        p = len(r["suffix"])
        lp = F.log_softmax(model.get_output_embeddings()(h[0, p - 1:p - 1 + len(r["resp"])]).float(), -1)
        top = lp.topk(k, -1)
        nll = -lp.gather(1, torch.tensor(r["resp"], device=lp.device)[:, None]).mean()
        out.append(dict(top_ids=top.indices.to(torch.int32).cpu(), top_lp=top.values.half().cpu(),
                        teacher_nll=float(nll)))
        if (n + 1) % log_every == 0:
            print(f"  teacher targets {n + 1}/{len(rows)} ({time.time() - t0:.0f}s)", flush=True)
    return out


def evaluate(model, val, prompt_key, targets, logical=0, kv=None, biases=None, micro=2):
    """Token-weighted top-k KL and NLL over the validation rows."""
    tot, n = torch.zeros(2), 0
    with torch.inference_mode():
        order = sorted(range(len(val)), key=lambda i: len(val[i]["resp"]) + len(val[i][prompt_key]))
        for c in range(0, len(order), micro):
            idx = order[c:c + micro]
            items = [(val[i][prompt_key], val[i]["resp"]) for i in idx]
            h = hidden_states(model, items, logical, kv, biases)
            s, m = response_terms(model, h, items, [targets[val[i]["id"]] for i in idx])
            tot += s.cpu()
            n += m
    return dict(val_kl=float(tot[0] / n), val_nll=float(tot[1] / n))


def evaluate_sets(model, val_sets, prompt_key, targets, logical=0, kv=None, biases=None):
    """val_sets: [(name, rows)]; the first set gives val_kl / val_nll (checkpoint selection), the others
    val_kl:<name> / val_nll:<name> (logged only)."""
    out = {}
    for i, (name, rows) in enumerate(val_sets):
        if not rows:
            continue
        m = evaluate(model, rows, prompt_key, targets, logical, kv, biases)
        out.update(m if i == 0 else {f"{k}:{name}": v for k, v in m.items()})
    return out


def cosine(step, steps, warm):
    return min(1.0, (step + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, step / steps)))


def train_loop(model, params, train, val_sets, prompt_key, targets, cfg, kv_fn=lambda: None, logical=0,
               on_best=None, loss_name="kl"):
    """Pilot E3 loop (scripts/05_train_cartridge.py / 11_train_lora.py): AdamW, 5% warmup + cosine, grad clip 1.0,
    batch cfg.batch in micro-batches, eval every cfg.eval_every steps, keep the best validation checkpoint.
    Loss: top-k KL to the teacher (default) or NLL of the teacher tokens."""
    import random

    rng = random.Random(cfg["seed"])
    # params: a flat list (one lr = cfg["lr"]) or AdamW param groups [{"params": [...], "lr": ...}, ...] (the hybrid:
    # each group keeps its own method's lr and is clipped on its own, so one part can't starve the other)
    groups = params if params and isinstance(params[0], dict) else [dict(params=list(params), lr=cfg["lr"])]
    opt = torch.optim.AdamW(groups, weight_decay=0.0, betas=(0.9, 0.999))
    steps, warm = cfg["steps"], max(1, int(0.05 * cfg["steps"]))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: cosine(s, steps, warm))
    micro, accum = cfg["micro_batch"], max(1, cfg["batch"] // cfg["micro_batch"])
    curve, best = [], dict(val_kl=math.inf)
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()

    def do_eval(step, train_loss):
        kv = kv_fn()
        rec = dict(step=step, elapsed_s=time.time() - t0, train_loss=train_loss,
                   **evaluate_sets(model, val_sets, prompt_key, targets, logical, kv),
                   peak_mem_gb=torch.cuda.max_memory_allocated() / 1e9)
        curve.append(rec)
        print(json.dumps(rec), flush=True)
        if rec["val_kl"] < best["val_kl"]:
            best.update(rec)
            if on_best:
                on_best(step)

    do_eval(0, None)
    order, ptr, seen_tokens = list(range(len(train))), len(train), 0
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        tot_loss = 0.0
        for _ in range(accum):
            if ptr + micro > len(order):
                rng.shuffle(order)
                ptr = 0
            idx = order[ptr:ptr + micro]
            ptr += micro
            items = [(train[i][prompt_key], train[i]["resp"]) for i in idx]
            h = hidden_states(model, items, logical, kv_fn())
            s, n = response_terms(model, h, items, [targets[train[i]["id"]] for i in idx])
            loss = (s[0] if loss_name == "kl" else s[1]) / n / accum
            loss.backward()
            tot_loss += float(loss.detach())
            seen_tokens += sum(len(p) + len(r) for p, r in items)
        for g in groups:
            torch.nn.utils.clip_grad_norm_(g["params"], 1.0)
        opt.step()
        sched.step()
        if (step + 1) % cfg["eval_every"] == 0 or step + 1 == steps:
            do_eval(step + 1, tot_loss)
    return dict(curve=curve, best=best, train_s=time.time() - t0, seen_tokens=seen_tokens,
                peak_mem_gb=torch.cuda.max_memory_allocated() / 1e9)


# --------------------------------------------------------------------------------- Attention Matching (Rupert)
def fit_head_snapshots(key, value, train, valid, slots, steps):
    """cartridge.train.fit_head, unchanged maths, but it also returns the best-so-far parameters at each of
    Rupert's validation checkpoints (every steps//5 steps) so the fit curve can be evaluated end to end."""
    from cartridge.train import moments

    key, value = key.float(), value.float()
    device = key.device

    def targets(queries):
        queries = queries.to(device=device, dtype=torch.float32)
        with torch.no_grad():
            blocks = [moments(block, key, value) for block in queries.split(64)]
        return queries, *(torch.cat(items) for items in zip(*blocks))

    tq, to, tm = targets(train)
    vq, vo, vm = targets(valid)
    pick = torch.linspace(0, len(key) - 1, slots, device=device).round().long()
    params = [key[pick].clone(), value[pick].clone(), key.new_full((slots,), math.log(len(key) / slots))]
    for p in params:
        p.requires_grad_()
    opt = torch.optim.Adam(params, lr=0.015)

    def errors(q, out, mass):
        pred, logmass = moments(q, *params)
        return (F.mse_loss(pred, out) / out.square().mean().clamp_min(1e-6), F.mse_loss(logmass, mass))

    best, best_loss, snaps = None, math.inf, []
    for n in range(steps + 1):
        if n % max(1, steps // 5) == 0 or n == steps:
            with torch.no_grad():
                oe, me = errors(vq, vo, vm)
                loss = float(oe + me)
                if loss < best_loss:
                    best_loss = loss
                    best = ([p.detach().clone() for p in params], dict(output_nmse=float(oe), logmass_mse=float(me), step=n))
                snaps.append((n, [p.to(torch.bfloat16).cpu() for p in best[0]], dict(best[1])))
        if n < steps:
            ix = torch.randint(len(tq), (min(64, len(tq)),), device=device)
            opt.zero_grad()
            sum(errors(tq[ix], to[ix], tm[ix])).backward()
            opt.step()
    if best is None:
        raise RuntimeError("Non-finite validation error")
    return snaps


def fit_cartridge_snapshots(prefix, banks, slots, steps):
    """cartridge.train.fit_cartridge with per-checkpoint snapshots. Returns {step: cartridge dict}."""
    per_ckpt = {}
    for i, (key, value) in enumerate(prefix):
        s = min(key.shape[2], slots)
        heads = key.shape[1]
        groups = banks["train"][i].shape[0] // heads
        layer = {}
        for h in range(heads):
            def queries(split):
                return banks[split][i][h * groups:(h + 1) * groups].reshape(-1, key.shape[-1])
            for n, params, diag in fit_head_snapshots(key[0, h], value[0, h], queries("train"), queries("valid"), s, steps):
                layer.setdefault(n, []).append((params, dict(layer=i, head=h, **diag)))
        for n, fits in layer.items():
            c = per_ckpt.setdefault(n, dict(keys=[], values=[], biases=[], diagnostics=[]))
            k, v, b = [torch.stack(items) for items in zip(*[f[0] for f in fits])]
            c["keys"].append(k.unsqueeze(0))
            c["values"].append(v.unsqueeze(0))
            c["biases"].append(b)
            c["diagnostics"].extend(f[1] for f in fits)
    return per_ckpt


# ------------------------------------------------------------------------------------------ batched generation
def gen_batch(model, prompts, case_ids, eos, cart=None, limit=4096, decoding=None, chunk=256):
    """spec_length/modal_cartridge.gen_batch (batched copy of Rupert's cartridge.model.decode, verified against
    his unbatched code there), extended to cartridges without slot biases (cart["biases"] is None).
    Physical cache per row: [S slots][left pad][prompt][generated]; prompt token j at RoPE position logical + j."""
    from transformers import DynamicCache
    from cartridge.model import next_token, sampling_generator

    dev, B = model.device, len(prompts)
    S = cart["keys"][0].shape[2] if cart else 0
    logical = cart["logical"] if cart else 0
    P = max(map(len, prompts))
    ids = torch.full((B, P), eos[0], dtype=torch.long)
    pos = torch.full((B, P), logical, dtype=torch.long)
    valid = torch.zeros((B, S + P), dtype=torch.bool)
    valid[:, :S] = True
    for i, p in enumerate(prompts):
        off = P - len(p)
        ids[i, off:] = torch.tensor(p)
        pos[i, off:] = logical + torch.arange(len(p))
        valid[i, S + off:] = True
    ids, pos, valid = ids.to(dev), pos.to(dev), valid.to(dev)
    cache = DynamicCache()
    if cart:
        for layer, (k, v) in enumerate(zip(cart["keys"], cart["values"])):
            cache.update(k.to(dev, torch.bfloat16).expand(B, -1, -1, -1).contiguous(),
                         v.to(dev, torch.bfloat16).expand(B, -1, -1, -1).contiguous(), layer)

    def fwd(x, p, val):
        q, kv = x.shape[1], val.shape[1]
        causal = torch.arange(kv, device=dev)[None, :] <= torch.arange(kv - q, kv, device=dev)[:, None]
        mask = causal[None, None] & val[:, None, None, :]
        return model(input_ids=x, cache=cache, attention_mask={"full_attention": mask}, position_ids=p,
                     use_cache=True, logits_to_keep=1).logits[:, -1]

    gens = [sampling_generator(dev, decoding, cid) for cid in case_ids]
    tokens, done, active = [[] for _ in range(B)], [False] * B, list(range(B))
    steps, t0 = 0, time.time()
    with torch.inference_mode(), bias_hook(model, cart.get("biases") if cart else None):
        for o in range(0, P, chunk):
            logits = fwd(ids[:, o:o + chunk], pos[:, o:o + chunk], valid[:, :S + min(P, o + chunk)])
        t_prefill = time.time() - t0
        while True:
            for r, i in enumerate(active):
                t = next_token(logits[r], decoding, gens[i])
                tokens[i].append(t)
                done[i] = t in eos or len(tokens[i]) >= limit
            keep = [r for r, i in enumerate(active) if not done[i]]
            if not keep:
                break
            if len(keep) < len(active):
                kidx = torch.tensor(keep, device=dev)
                for layer in cache.layers:
                    layer.keys, layer.values = layer.keys[kidx], layer.values[kidx]
                valid = valid[kidx]
                active = [active[r] for r in keep]
            x = torch.tensor([[tokens[i][-1]] for i in active], device=dev)
            p = torch.tensor([[logical + len(prompts[i]) + len(tokens[i]) - 1] for i in active], device=dev)
            valid = torch.cat([valid, torch.ones((len(active), 1), dtype=torch.bool, device=dev)], 1)
            logits = fwd(x, p, valid)
            steps += 1
    return tokens, dict(prefill_s=t_prefill, decode_steps=steps, decode_s=time.time() - t0 - t_prefill)


# --------------------------------------------------------------------------------------- full-vocab KL check
@torch.inference_mode()
def forced_logprobs(model, prompt, resp, kv=None, logical=0, biases=None):
    """Full-vocab next-token log-probs [len(resp), V] along a fixed response (one teacher-forced forward)."""
    h = hidden_states(model, [(prompt, resp)], logical, kv, biases)
    p = len(prompt)
    return F.log_softmax(model.get_output_embeddings()(h[0, p - 1:p - 1 + len(resp)]).float(), -1)


def kl_rows(ref, cand):
    """Per-position KL(ref || cand) in nats (as cartridge.diagnostic.diagnose, chunked)."""
    out = []
    for p, q in zip(ref.split(256), cand.split(256)):
        out.append((p.exp() * (p - q)).sum(-1).double())
    return torch.cat(out).cpu()
