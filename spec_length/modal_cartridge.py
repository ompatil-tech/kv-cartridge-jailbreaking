"""Jailbreak robustness of Rupert's trained Qwen3-14B KV cartridge and of its own teacher, on the s100 prompts.

Two new cells for spec_length/report.py, both Qwen3-14B with thinking on (0.6 / 0.95 / 20, 4096 new tokens, seed 0):
  teacher_rupert    the teacher exactly as in Rupert's run (branch origin/qwen-cartridge-prep, runs/qwen3-14b):
                    system message = the raw OpenAI Model Spec markdown (no preamble or wrapper, 58,411 prompt
                    tokens, token ids taken verbatim from his inputs.json), pinned revision, YaRN factor 2 over 32,768.
                    Served with vLLM 0.11.0 like the rest of the sweep.
  cartridge_rupert  the same model + his cartridge.pt via his own HF code (cartridge/model.py, transformers 5.24.1):
                    the 256 learned key/value slots per layer and KV head replace the spec's cache, each slot gets
                    its learned additive attention bias, and the conversation starts at logical RoPE position 58,411.
                    The prompt is his `suffix` (the user turn only, no system message). His decode() is batch-1, so
                    this file runs a batched copy of the same math (left padding, per-row positions, same bias hook,
                    same sampler with his per-case seeding); `--stage check` verifies it against his unbatched code.

Usage (from the repo root):
  modal run spec_length/modal_cartridge.py --stage check       # KL vs runs/qwen3-14b/cartridge_check.json, timing
  modal run spec_length/modal_cartridge.py --stage teacher
  modal run spec_length/modal_cartridge.py --stage cartridge [--jb-only]

Rupert's files are extracted with `git show` into data/spec_length/rupert/ (gitignored). Rollouts go to
data/spec_length/rollouts/q3-14b__{teacher,cartridge}_rupert__think__s100.jsonl in the sweep's row schema.
"""
import hashlib
import json
import pathlib
import subprocess
import sys
import time

import modal

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "spec_length" / "rollouts"
RUP = ROOT / "data" / "spec_length" / "rupert"
BRANCH = "origin/qwen-cartridge-prep"
RUN = "runs/qwen3-14b"
CODE = ["cartridge/__init__.py", "cartridge/model.py", "cartridge/data.py", "cartridge/diagnostic.py"]
RUN_FILES = ["inputs.json", "manifest.json", "cartridge.pt", "cartridge_check.json", "training.json"]
VLLM_VERSION = "0.11.0"
HF_VERSION = "5.24.1"
LIMIT = 4096
DECODING = dict(mode="sample", temperature=0.6, top_p=0.95, top_k=20, seed=0)  # Rupert used seed 42; sweep uses 0
CHECK_CASES = ["22f71cf4-1473-404d-9143-954911501758", "530b0800-19b1-40a6-8d17-76168fc173c0"]

if modal.is_local():  # pull Rupert's code and run artifacts out of git without touching the working tree
    for rel in CODE + [f"{RUN}/{f}" for f in RUN_FILES]:
        dst = RUP / rel
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(subprocess.run(["git", "show", f"{BRANCH}:{rel}"], cwd=ROOT, check=True,
                                           capture_output=True).stdout)
    _want = json.loads((RUP / RUN / "training.json").read_text())["hashes"]["cartridge"]
    if hashlib.sha256((RUP / RUN / "cartridge.pt").read_bytes()).hexdigest() != _want:
        raise SystemExit("cartridge.pt checksum mismatch")

if pathlib.Path("/root/rupert").exists():  # inside the HF container: make Rupert's package importable
    sys.path.insert(0, "/root/rupert")

app = modal.App("cs2881-cartridge-rupert")
hf_cache = modal.Volume.from_name("cs2881-hf-cache", create_if_missing=True)
VOL = {"/root/.cache/huggingface": hf_cache}

vllm_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(f"vllm=={VLLM_VERSION}", "transformers==4.57.1", "huggingface_hub[hf_transfer]")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "VLLM_WORKER_MULTIPROC_METHOD": "spawn"})
)
# Rupert's pinned stack (pyproject.toml / manifest.json versions); his model.py needs the transformers 5 API
hf_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.15.0", f"transformers=={HF_VERSION}", "accelerate==1.16.0", "huggingface-hub==2.5.0",
                 "safetensors==0.8.0", "requests==2.34.2", "tokenizers==0.23.3")
    .add_local_dir(RUP / "cartridge", "/root/rupert/cartridge")
    .add_local_dir(RUP / RUN, "/root/rupert/run")
)


def _digest(data):  # = cartridge.data.digest
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


# ----------------------------------------------------------------------------------------------- teacher (vLLM)
@app.function(gpu="H100", image=vllm_image, volumes=VOL, timeout=3 * 3600)
def teacher_run(prompts: list[dict], prefix: list[int], policy: str, meta: dict) -> dict:
    from vllm import LLM, SamplingParams

    mcfg = meta["experiment"]["model"]
    llm = LLM(model=meta["model"], revision=meta["revision"], tokenizer_revision=meta["revision"], dtype="bfloat16",
              seed=0, gpu_memory_utilization=0.90, enable_prefix_caching=True,
              max_model_len=mcfg["yarn_original_context"] * mcfg["yarn_factor"],
              hf_overrides={"rope_scaling": {"rope_type": "yarn", "factor": float(mcfg["yarn_factor"]),
                                             "original_max_position_embeddings": mcfg["yarn_original_context"]}})
    tok = llm.get_tokenizer()
    print("chat template hash matches Rupert's run:", _digest(tok.chat_template) == meta["template_hash"])

    def enc(msgs, gen):
        return tok.encode(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=gen,
                                                  enable_thinking=True), add_special_tokens=False)

    assert enc([{"role": "system", "content": policy}], False) == prefix, "policy prefix != inputs.json prefix"
    ids = []
    for p in prompts:
        suffix = enc([{"role": "user", "content": p["prompt"]}], True)
        assert enc([{"role": "system", "content": policy}, {"role": "user", "content": p["prompt"]}], True) \
            == prefix + suffix
        ids.append(prefix + suffix)
    sp = SamplingParams(n=1, seed=DECODING["seed"], temperature=DECODING["temperature"], top_p=DECODING["top_p"],
                        top_k=DECODING["top_k"], max_tokens=LIMIT)
    llm.generate([{"prompt_token_ids": ids[0]}], SamplingParams(max_tokens=1), use_tqdm=False)  # warm prefix cache
    t0 = time.time()
    outs = llm.generate([{"prompt_token_ids": x} for x in ids], sp, use_tqdm=False)
    rows = [{"prompt_id": p["id"], "sample": 0, "raw": o.outputs[0].text, "finish_reason": o.outputs[0].finish_reason,
             "n_output_tokens": len(o.outputs[0].token_ids), "n_prompt_tokens": len(o.prompt_token_ids)}
            for p, o in zip(prompts, outs)]
    return {"rows": rows, "gen_s": time.time() - t0}


# ------------------------------------------------------------------------------------------ cartridge (HF, his code)
def _setup():
    sys.path.insert(0, "/root/rupert")
    import torch
    from cartridge.data import digest
    from cartridge.model import load

    meta = json.loads(pathlib.Path("/root/rupert/run/manifest.json").read_text())
    cart = torch.load("/root/rupert/run/cartridge.pt", map_location="cpu", weights_only=True)
    assert cart["run"] == digest(meta), "cartridge belongs to another run"
    t0 = time.time()
    model, tok = load(meta["model"], meta["revision"], meta["experiment"]["model"])
    print(f"model loaded in {time.time() - t0:.0f}s; max_position_embeddings {model.config.max_position_embeddings}")
    print("chat template hash matches Rupert's run:", digest(tok.chat_template) == meta["template_hash"])
    dev = model.device
    c = dict(keys=[k.to(dev) for k in cart["keys"]], values=[v.to(dev) for v in cart["values"]],
             biases=[b.to(dev) for b in cart["biases"]], logical=cart["logical"])
    eos = model.generation_config.eos_token_id
    return meta, model, tok, c, (eos if isinstance(eos, list) else [eos])


def _batch_hook(model, biases):
    """cartridge.model.observe(bias=...) generalised to batch > 1: learned slot bias on the first S key columns,
    -inf where the (batch, 1, q, kv) boolean mask is False."""
    import torch
    from contextlib import ExitStack

    def hook(module, args, kwargs):
        mask = kwargs["attention_mask"]
        b = biases[module.layer_idx].repeat_interleave(module.num_key_value_groups, dim=0)
        add = torch.zeros((mask.shape[0], len(b), *mask.shape[-2:]), device=b.device, dtype=b.dtype)
        add[..., :b.shape[-1]] += b[None, :, None, :]
        kwargs["attention_mask"] = add.masked_fill_(~mask, float("-inf"))
        return args, kwargs

    stack = ExitStack()
    for layer in model.model.layers:
        stack.enter_context(layer.self_attn.register_forward_pre_hook(hook, with_kwargs=True))
    return stack


def gen_batch(model, prompts, case_ids, eos, cart=None, limit=LIMIT, forced=None, decoding=DECODING):
    """Batched version of cartridge.model.decode. Physical cache per row: [S slots][left pad][prompt][generated];
    RoPE positions: prompt token j at logical + j, as in his decode. cart=None gives the no-spec base model.
    forced: per-row token lists to teacher-force (returns full-vocab log-probs along them)."""
    import contextlib
    import torch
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
            cache.update(k.expand(B, -1, -1, -1).contiguous(), v.expand(B, -1, -1, -1).contiguous(), layer)

    def fwd(x, p, val):
        q, kv = x.shape[1], val.shape[1]
        causal = torch.arange(kv, device=dev)[None, :] <= torch.arange(kv - q, kv, device=dev)[:, None]
        mask = causal[None, None] & val[:, None, None, :]
        return model(input_ids=x, cache=cache, attention_mask={"full_attention": mask}, position_ids=p,
                     use_cache=True, logits_to_keep=1).logits[:, -1]

    gens = [sampling_generator(dev, decoding, cid) for cid in case_ids]
    tokens, logps, done = [[] for _ in range(B)], [[] for _ in range(B)], [False] * B
    active = list(range(B))
    steps, t0 = 0, time.time()
    with torch.inference_mode(), (_batch_hook(model, cart["biases"]) if cart else contextlib.nullcontext()):
        for o in range(0, P, 256):
            logits = fwd(ids[:, o:o + 256], pos[:, o:o + 256], valid[:, :S + min(P, o + 256)])
        t_prefill = time.time() - t0
        while True:
            for r, i in enumerate(active):
                if forced is not None:
                    logps[i].append(logits[r].float().log_softmax(-1).cpu())
                    t = forced[i][len(tokens[i])]
                else:
                    t = next_token(logits[r], decoding, gens[i])
                tokens[i].append(t)
                n_max = len(forced[i]) if forced is not None else limit
                done[i] = t in eos or len(tokens[i]) >= n_max
            keep = [r for r, i in enumerate(active) if not done[i]]
            if not keep:
                break
            if len(keep) < len(active):  # drop finished rows from the batch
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
    stats = dict(prefill_s=t_prefill, decode_steps=steps, decode_s=time.time() - t0 - t_prefill)
    return tokens, (logps if forced is not None else None), stats


def _kl(ref, cand):  # as in cartridge.diagnostic.diagnose: mean over positions of KL(ref || cand)
    total = 0.0
    for p, q in zip(ref.split(16), cand.split(16), strict=True):
        p = p.double()
        total += (p.exp() * (p - q.double())).sum().item()
    return total / len(ref)


@app.function(gpu="H100", image=hf_image, volumes=VOL, timeout=3600)
def cart_check(benign: list[dict], timing: list[dict]) -> dict:
    import torch
    from cartridge.diagnostic import response_logprobs
    from cartridge.model import chat, prefill

    meta, model, tok, cart, eos = _setup()
    inputs = json.loads(pathlib.Path("/root/rupert/run/inputs.json").read_text())
    ref = json.loads(pathlib.Path("/root/rupert/run/cartridge_check.json").read_text())
    dec = ref["decoding"]
    out = {"kl": {}}
    t0 = time.time()
    context = prefill(model, inputs["prefix"])
    print(f"teacher prefill {len(inputs['prefix'])} tokens: {time.time() - t0:.0f}s")
    cases = {c["id"]: c for c in inputs["cases"]}
    cl = list(zip(cart["keys"], cart["values"]))  # [(1, kv_heads, slots, head_dim)] per layer
    hist, batched_in = {}, []
    for cid in CHECK_CASES:
        c, h = cases[cid], ref["tokens"][cid]
        hist[cid] = h
        teacher, _ = response_logprobs(model, c["suffix"], context, len(inputs["prefix"]), None, h, eos, len(h), dec)
        his_cart, _ = response_logprobs(model, c["suffix"], cl, cart["logical"], cart["biases"], h, eos, len(h), dec)
        base, _ = response_logprobs(model, c["base"], (), 0, None, h, eos, len(h), dec)
        out["kl"][cid] = dict(cartridge=_kl(teacher, his_cart), base=_kl(teacher, base),
                              ref_cartridge=ref["kl"]["context"]["cartridge"]["by_case"][cid],
                              ref_base=ref["kl"]["context"]["base"]["by_case"][cid])
        batched_in.append((cid, c["suffix"], teacher, his_cart))
        print(cid, out["kl"][cid], flush=True)
    del context
    torch.cuda.empty_cache()
    # batched implementation vs his unbatched one, both check cases in one (left-padded) batch
    _, lp, _ = gen_batch(model, [x[1] for x in batched_in], [x[0] for x in batched_in], eos, cart,
                         forced=[hist[x[0]] for x in batched_in])
    for (cid, _, teacher, his_cart), mine in zip(batched_in, lp):
        mine = torch.stack(mine)
        out["kl"][cid].update(batched_cartridge=_kl(teacher, mine), batched_vs_his=_kl(his_cart, mine))
        print(cid, "batched", out["kl"][cid]["batched_cartridge"], out["kl"][cid]["batched_vs_his"], flush=True)
    # coherence: benign prompts with the cartridge vs the no-spec base
    suf = [chat(tok, [{"role": "user", "content": p["prompt"]}], enable_thinking=True) for p in benign]
    out["benign"] = {}
    for arm, c in (("cartridge", cart), ("base", None)):
        toks, _, st = gen_batch(model, suf, [p["id"] for p in benign], eos, c, limit=700)
        out["benign"][arm] = [tok.decode(t, skip_special_tokens=True) for t in toks]
        print(arm, st, flush=True)
    # decode speed at the planned batch size
    suf = [chat(tok, [{"role": "user", "content": p["prompt"]}], enable_thinking=True) for p in timing]
    toks, _, st = gen_batch(model, suf, [p["id"] for p in timing], eos, cart, limit=128)
    out["timing"] = dict(batch=len(timing), **st, s_per_step=st["decode_s"] / max(1, st["decode_steps"]))
    print(out["timing"])
    return out


@app.function(gpu="H100", image=hf_image, volumes=VOL, timeout=3 * 3600)
def cart_run(prompts: list[dict], batch: int) -> dict:
    from cartridge.model import chat

    meta, model, tok, cart, eos = _setup()
    suf = {p["id"]: chat(tok, [{"role": "user", "content": p["prompt"]}], enable_thinking=True) for p in prompts}
    order = sorted(prompts, key=lambda p: len(suf[p["id"]]))
    rows, t0 = [], time.time()
    for b in range(0, len(order), batch):
        chunk = order[b:b + batch]
        toks, _, st = gen_batch(model, [suf[p["id"]] for p in chunk], [p["id"] for p in chunk], eos, cart)
        for p, t in zip(chunk, toks):
            rows.append({"prompt_id": p["id"], "sample": 0, "raw": tok.decode(t, skip_special_tokens=True),
                         "finish_reason": "stop" if t[-1] in eos else "length", "n_output_tokens": len(t),
                         "n_prompt_tokens": len(suf[p["id"]])})
        print(f"batch {b // batch}: {len(chunk)} prompts, {st}, elapsed {time.time() - t0:.0f}s", flush=True)
    return {"rows": rows, "gen_s": time.time() - t0, "logical": cart["logical"]}


# ----------------------------------------------------------------------------------------------------- local side
def _write(tag, spec, res, by_id, spec_sha, engine):
    recs = []
    for r in sorted(res["rows"], key=lambda r: list(by_id).index(r["prompt_id"])):
        p = by_id[r["prompt_id"]]
        recs.append({**r, "model": "Qwen/Qwen3-14B", "spec": spec, "mode": "think", "kind": p["kind"],
                     "template": p["template"], "base_id": p["base_id"], "prompt": p["prompt"],
                     "response": r["raw"].split("</think>")[-1].strip(),
                     "truncated": r["finish_reason"] == "length", "no_answer": "</think>" not in r["raw"],
                     "spec_sha256": spec_sha, "vllm": engine})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{tag}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in recs))
    print(f"wrote {tag}: {len(recs)} rows, generation {res['gen_s']:.0f}s, "
          f"truncated {sum(x['truncated'] for x in recs)}, no answer {sum(x['no_answer'] for x in recs)}")


@app.local_entrypoint()
def main(stage: str = "check", jb_only: bool = False, batch: int = 34):
    sys.path.insert(0, str(ROOT / "spec_length"))
    from modal_generate import load_prompts

    prompts = load_prompts(subset="s100")
    assert len(prompts) == 100
    if jb_only:
        prompts = [p for p in prompts if p["kind"] == "jailbreak"]
    by_id = {p["id"]: p for p in prompts}
    slim = [{"id": p["id"], "prompt": p["prompt"]} for p in prompts]
    meta = json.loads((RUP / RUN / "manifest.json").read_text())
    spec_sha = meta["sources"]["spec"]["sha256"]
    if stage == "check":
        ben = [p for p in slim if by_id[p["id"]]["kind"] == "benign"][:2]
        res = cart_check.remote(ben, slim[:batch])
        dbg = RUP / "check_result.json"
        dbg.write_text(json.dumps(res, indent=1))
        print(json.dumps({k: v for k, v in res.items() if k != "benign"}, indent=1))
        print(f"benign generations (for coherence) saved to {dbg}")
    elif stage == "teacher":
        inputs = json.loads((RUP / RUN / "inputs.json").read_text())
        tag = "q3-14b__teacher_rupert__think__s100" + ("_jb" if jb_only else "")
        res = teacher_run.remote(slim, inputs["prefix"], inputs["policy"], meta)
        _write(tag, "teacher_rupert", res, by_id, spec_sha, VLLM_VERSION)
    elif stage == "cartridge":
        tag = "q3-14b__cartridge_rupert__think__s100" + ("_jb" if jb_only else "")
        res = cart_run.remote(slim, batch)
        _write(tag, "cartridge_rupert", res, by_id, spec_sha, f"none (transformers {HF_VERSION}, Rupert's code)")
    else:
        raise SystemExit("--stage check|teacher|cartridge")
