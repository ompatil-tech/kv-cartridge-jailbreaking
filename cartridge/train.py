import math
import os
import statistics
import tempfile
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
from torch.nn import functional as F

from .model import Branch, decode, observe, prefill, step, sync


def save_tensor(path, value):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        name = temp.name
    try:
        torch.save(value, name)
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def moments(query, key, value, bias=None):
    scores = (query @ key.T) * (key.shape[-1] ** -0.5)
    if bias is not None:
        scores = scores + bias
    return scores.softmax(-1) @ value, scores.logsumexp(-1)


def fit_head(key, value, train, valid, slots, steps):
    key, value = key.float(), value.float()
    device = key.device

    def targets(queries):
        queries = queries.to(device=device, dtype=torch.float32)
        with torch.no_grad():
            blocks = [moments(block, key, value) for block in queries.split(64)]
        return queries, *(torch.cat(items) for items in zip(*blocks))

    tq, to, tm = targets(train)
    vq, vo, vm = targets(valid)
    pick = torch.linspace(0, len(key)-1, slots, device=device).round().long()
    params = [key[pick].clone(), value[pick].clone(),
              key.new_full((slots,), math.log(len(key) / slots))]
    for p in params:
        p.requires_grad_()
    opt = torch.optim.Adam(params, lr=0.015)

    def errors(q, out, mass):
        pred, logmass = moments(q, *params)
        return (F.mse_loss(pred, out) / out.square().mean().clamp_min(1e-6),
                F.mse_loss(logmass, mass))

    best = None
    best_loss = math.inf
    for n in range(steps+1):
        if n % max(1, steps//5) == 0 or n == steps:
            with torch.no_grad():
                output_error, mass_error = errors(vq, vo, vm)
                loss = float(output_error + mass_error)
                if loss < best_loss:
                    best_loss = loss
                    best = ([p.detach().clone() for p in params],
                            dict(output_nmse=float(output_error), logmass_mse=float(mass_error), step=n))
        if n < steps:
            ix = torch.randint(len(tq), (min(64, len(tq)),), device=device)
            opt.zero_grad()
            sum(errors(tq[ix], to[ix], tm[ix])).backward()
            opt.step()
    if best is None:
        raise RuntimeError("Non-finite validation error")
    return best


@torch.no_grad()
def teacher_answers(model, prefix, length, rows, eos, limit, store, run_key, decoding):
    samples = {"train": [], "valid": []}
    responses = []
    generated = 0
    for r in rows:
        def generate():
            nonlocal generated
            tokens, _ = decode(model, r["suffix"], limit, eos, prefix, length,
                               decoding=decoding, case_id=r["id"])
            generated += 1
            return tokens
        response = store.cached("teacher", [run_key, r["id"], limit], generate)
        samples[r["split"]].append((r["base"], response))
        responses.append(response)
    return samples, responses, generated


@torch.no_grad()
def collect_queries(model, prefix, length, rows, responses):
    banks = {split: [[] for _ in prefix] for split in ("train", "valid")}
    rng = torch.Generator().manual_seed(42)
    for r, response in zip(rows, responses, strict=True):
        ids = r["suffix"] + response
        sampled = torch.randperm(len(ids), generator=rng)[:4]
        def collect(layer, query):
            banks[r["split"]][layer].append(query[:, sampled].cpu())
        with observe(model, collector=collect):
            step(model, ids, Branch(prefix), length, length)
    return {s: [torch.cat(parts, dim=1) for parts in layers] for s, layers in banks.items()}


def fit_cartridge(prefix, banks, slots, steps):
    keys, values, biases, diagnostics = [], [], [], []
    for i, (key, value) in enumerate(prefix):
        slots = min(key.shape[2], slots)
        heads = key.shape[1]
        groups = banks["train"][i].shape[0] // heads
        fits = []
        for h in range(heads):
            def queries(split):
                return banks[split][i][h*groups:(h+1)*groups].reshape(-1, key.shape[-1])
            params, diag = fit_head(key[0,h], value[0,h], queries("train"),
                                    queries("valid"), slots, steps)
            fits.append([p.to(key.dtype).cpu() for p in params])
            diagnostics.append(dict(layer=i, head=h, **diag))
        k, v, b = [torch.stack(items) for items in zip(*fits)]
        keys.append(k.unsqueeze(0))
        values.append(v.unsqueeze(0))
        biases.append(b)
    return dict(keys=keys, values=values, biases=biases, diagnostics=diagnostics)


TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj"]


def adapter(model, rank):
    return get_peft_model(model, LoraConfig(r=rank, lora_alpha=2*rank, target_modules=TARGETS,
                                             lora_dropout=0, bias="none", task_type="CAUSAL_LM"))


def fit_lora(model, samples, count, epochs):
    units = sum(m.in_features + m.out_features for n, m in model.named_modules()
                if n.split(".")[-1] in TARGETS)
    rank = max(1, round(count / units))
    net = adapter(model, rank)
    opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=2e-4)

    def loss(prompt, response):
        ids = torch.tensor([prompt + response], device=model.device)
        labels = ids.clone()
        labels[:, :len(prompt)] = -100
        return net(input_ids=ids, labels=labels, use_cache=False).loss

    best_loss = math.inf
    best = None
    for epoch in range(epochs):
        net.train()
        for idx in torch.randperm(len(samples["train"])).tolist():
            opt.zero_grad()
            loss(*samples["train"][idx]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            total = sum(len(resp) for _, resp in samples["valid"])
            val = sum(float(loss(prompt, resp))*len(resp) for prompt, resp in samples["valid"]) / total
        if val < best_loss:
            best_loss = val
            best = dict(rank=rank, epoch=epoch+1, valid_nll=val, weights={
                k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(
                    net, save_embedding_layers=False).items()})
    if best is None:
        raise RuntimeError("Non-finite LoRA validation loss")
    return best


def restore_lora(model, artifact):
    net = adapter(model, artifact["rank"])
    set_peft_model_state_dict(net, artifact["weights"])
    return net.merge_and_unload().eval().requires_grad_(False)


def train(model, prefix_ids, rows, eos, cfg, store, run_key):
    root = store.root
    sync(model)
    run_start = time.perf_counter()
    prefix = prefill(model, prefix_ids)
    sync(model)
    prefill_s = time.perf_counter() - run_start
    start = time.perf_counter()
    samples, responses, generated = teacher_answers(model, prefix, len(prefix_ids), rows, eos,
                                                    cfg["tokens"], store, run_key, cfg["decoding"])
    sync(model)
    answers_s = time.perf_counter() - start
    start = time.perf_counter()
    banks = collect_queries(model, prefix, len(prefix_ids), rows, responses)
    sync(model)
    queries_s = time.perf_counter() - start
    start = time.perf_counter()
    cart = fit_cartridge(prefix, banks, cfg["slots"], cfg["steps"])
    sync(model)
    cart_s = time.perf_counter()-start
    count = sum(t.numel() for field in ("keys", "values", "biases") for t in cart[field])
    cart.update(logical=len(prefix_ids), run=run_key)
    validation = {name: statistics.mean(row[name] for row in cart["diagnostics"])
                  for name in ("output_nmse", "logmass_mse")}
    save_tensor(root/"cartridge.pt", cart)
    del prefix, banks
    start = time.perf_counter()
    lora = fit_lora(model, samples, count, cfg["epochs"])
    sync(model)
    lora_s = time.perf_counter()-start
    lora["run"] = run_key
    save_tensor(root/"lora.pt", lora)
    return dict(training_wall_s=time.perf_counter() - run_start,
                teacher=dict(prefix_prefill_s=prefill_s, answers_s=answers_s,
                             generated=generated, cached=len(rows) - generated),
                shared_teacher_and_queries_s=prefill_s + answers_s + queries_s,
                cartridge=dict(params=count, query_collection_s=queries_s, training_s=cart_s, bytes=(root/"cartridge.pt").stat().st_size,
                               **validation),
                lora=dict(params=sum(t.numel() for t in lora["weights"].values()),
                          training_s=lora_s, bytes=(root/"lora.pt").stat().st_size,
                          rank=lora["rank"], valid_nll=lora["valid_nll"]))
