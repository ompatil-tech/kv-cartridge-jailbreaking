"""Training grid on Modal: fit `am` / `cart` / `lora` artifacts for Qwen3-8B from teacher answers, generate eval
rollouts with them, and compare them to the teacher by per-token KL. Design and file formats: grid/PLAN.md.

Methods (all three ~19M parameters, all distilling the same teacher answers):
  am    Attention Matching cartridge, Rupert's code (origin/qwen-cartridge-prep cartridge/train.py): 256 key/value
        slots + per-slot attention bias per layer and KV head, fitted per head to reproduce the document's attention
        output and mass at 4 sampled query positions per training row; best checkpoint per head by validation fit
        (200 Adam steps). 36 x 8 x 256 x (2*128 + 1) = 18.95M parameters.
  cart  gradient-trained cartridge, the pilot's recipe (safetycartridges scripts/05_train_cartridge.py, E3): a KV
        prefix of 256 tokens per layer (no slot biases), initialised from the KV of the document's first 256 tokens,
        trained end to end with top-20 KL(teacher || student) on response tokens; AdamW lr 2e-2, 5% warmup + cosine,
        clip 1.0, batch 16, best validation checkpoint. 36 x 8 x 256 x 2*128 = 18.87M parameters.
  lora  LoRA on q/k/v/o, rank chosen as in Rupert's fit_lora so the parameter count matches the am cartridge
        (rank 20 -> 19.17M), alpha = 2*rank, no document; trained with the SAME loop, objective, batch and steps as
        `cart` (pilot E3: identical data and objective, only the parameterisation differs), lr 2e-4.
        --lora-loss nll gives Rupert's objective (NLL of the teacher tokens) instead.
  hyb   half and half at the same budget: a 128-slot `cart` prefix (9.44M, lr 2e-2) + a rank-10 LoRA (9.58M, lr 2e-4)
        trained jointly with the same loop (each part clipped on its own). Artifact: cartridge.pt + lora.pt; at
        inference the LoRA is merged and the conversation starts at the cartridge's logical position. HF engine only.

Positions / RoPE: every model (teacher, students, base) runs with YaRN x4 over 32,768, exactly as the Phase 1
teacher that produced the answers. The document fits natively, but YaRN changes every rotary frequency and adds a
logit scale, so the teacher's distributions are only reproducible under YaRN x4, and AM keys are fitted post-RoPE so
the student must use the RoPE of the fit. Cartridge students keep the teacher's conversation positions (the
conversation starts at RoPE position len(doc) = 5,5xx, Rupert's `logical`); lora/base start at 0 like a plain chat.

Usage (from the repo root; add `--detach` and run under nohup for long jobs, logs in data/grid/logs/):
  modal run grid/modal_train.py::train --method all --train-file data/grid/train_L0.jsonl --tag L0
  modal run grid/modal_train.py::train --method cart --train-file ... --tag L0 --steps 300 --batch 16
  modal run grid/modal_train.py::generate --method am --tag L0 --eval-file data/grid/eval.jsonl
        [--out data/grid/rollouts/am__L0.jsonl]   (methods: am, cart, lora, base; lora uses vLLM unless --engine hf)
  modal run grid/modal_train.py::kl --arms am:L0,cart:L0,lora:L0 --heldout-file data/grid/heldout.jsonl

Training file rows: {"id", "messages", "teacher_raw", optional "split" ("train"|"val"), "assistant_prefix_raw",
"finish_reason"}. Validation rows: --val-file a.jsonl[,b.jsonl,...] (the first
selects checkpoints and AM fit validation; the others are logged in the curve as val_kl:<stem>), else the rows' split field, else a deterministic
10% (4..64 rows) of the training file. Rendering = Rupert's chat() (same as grid/render.py: raw ChatML fallback
for `developer` messages), so it matches the teacher's prompts.
Artifacts: Modal volume cs2881-grid at /<method>/<tag>/ (cartridge.pt | lora.pt + peft/, training.json);
teacher top-k targets are cached at /targets/<hash>.pt. Local copies of logs: data/grid/train_logs/.
"""
import hashlib
import json
import pathlib
import subprocess
import sys
import time

import modal

ROOT = pathlib.Path(__file__).resolve().parents[1]
GRID = ROOT / "data" / "grid"
RUP = GRID / "rupert"  # Rupert's package, extracted from git (gitignored data dir; the working tree is untouched)
BRANCH = "origin/qwen-cartridge-prep"
RUP_FILES = ["cartridge/__init__.py", "cartridge/model.py", "cartridge/data.py", "cartridge/train.py",
             "cartridge/diagnostic.py"]
MANIFEST = ROOT / "data" / "spec_length" / "manifest.json"
MODEL = "Qwen/Qwen3-8B"
YARN = dict(yarn_original_context=32768, yarn_factor=4)  # = Phase 1 teacher (spec_length/modal_generate.py)
DECODING = dict(mode="sample", temperature=0.6, top_p=0.95, top_k=20, seed=0)
LIMIT = 4096
VLLM_VERSION, HF_VERSION = "0.11.0", "5.24.1"
PRICE = {"H100": 3.95, "L40S": 1.95, "A100-80GB": 2.50, "H200": 4.54}  # $/GPU-hour list prices, for spend logs

if modal.is_local():
    for rel in RUP_FILES:
        dst = RUP / rel
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(subprocess.run(["git", "show", f"{BRANCH}:{rel}"], cwd=ROOT, check=True,
                                           capture_output=True).stdout)

if pathlib.Path("/root/rupert").exists():  # inside the HF container: Rupert's package + gridlib importable
    sys.path.insert(0, "/root/rupert")

app = modal.App("cs2881-grid-train")
hf_cache = modal.Volume.from_name("cs2881-hf-cache", create_if_missing=True)
grid_vol = modal.Volume.from_name("cs2881-grid", create_if_missing=True)
VOLS = {"/root/.cache/huggingface": hf_cache, "/grid": grid_vol}

hf_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.15.0", f"transformers=={HF_VERSION}", "accelerate==1.16.0", "huggingface-hub==2.5.0",
                 "safetensors==0.8.0", "requests==2.34.2", "tokenizers==0.23.3", "peft==0.22.0")
    .env({"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .add_local_dir(RUP / "cartridge", "/root/rupert/cartridge")
    .add_local_file(ROOT / "grid" / "gridlib.py", "/root/rupert/gridlib.py")
)
vllm_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(f"vllm=={VLLM_VERSION}", "transformers==4.57.1", "huggingface_hub[hf_transfer]")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "VLLM_WORKER_MULTIPROC_METHOD": "spawn"})
    .add_local_file(ROOT / "grid" / "render.py", "/root/render.py")
)
HF_KW = dict(image=hf_image, volumes=VOLS, timeout=3 * 3600)  # GPUs/timeouts fixed: modal 1.4 has no with_options


# ============================================================================================ container side
def _setup():
    sys.path.insert(0, "/root/rupert")
    import torch
    from cartridge.model import load

    t0 = time.time()
    model, tok = load(MODEL, "main", YARN)
    eos = model.generation_config.eos_token_id
    info = dict(load_s=time.time() - t0, gpu=torch.cuda.get_device_name(),
                max_position_embeddings=model.config.max_position_embeddings,
                rope=dict(model.config.rope_parameters))
    print(f"model loaded in {info['load_s']:.0f}s on {info['gpu']}", flush=True)
    return model, tok, (eos if isinstance(eos, list) else [eos]), info


def _split(rows, enc):
    import gridlib as G
    if any("split" in r for r in rows):
        for e in enc:
            e["split"] = ("valid" if e["split"] in ("val", "valid", "validation") else
                          e["split"] if e["split"].startswith("extra:") else "train")
    else:
        n_val = min(64, max(4, round(0.1 * len(rows))))
        val = set(sorted((e["id"] for e in enc), key=lambda i: G.digest([0, i]))[:n_val])
        for e in enc:
            e["split"] = "valid" if e["id"] in val else "train"
    sets = [("val", [e for e in enc if e["split"] == "valid"])]
    for name in sorted({e["split"] for e in enc if e["split"].startswith("extra:")}):
        sets.append((name[6:], [e for e in enc if e["split"] == name]))
    return [e for e in enc if e["split"] == "train"], sets


def _data(model, tok, doc, rows, cfg):
    """Tokenise, split, and get (cached) top-k teacher targets. Returns doc prefix ids, doc KV, train, val, targets."""
    import torch
    import gridlib as G
    from cartridge.model import prefill

    prefix_ids, enc = G.encode_rows(tok, doc, rows, cfg["max_resp"])
    train, val_sets = _split(rows, enc)
    val = val_sets[0][1]
    key = G.digest([MODEL, YARN, cfg["top_k"], cfg["max_resp"], G.digest(doc), [(e["id"], e["suffix"], e["resp"]) for e in enc]])
    path = pathlib.Path(f"/grid/targets/{key}.pt")
    t0 = time.time()
    doc_kv = prefill(model, prefix_ids)
    prefill_s = time.time() - t0
    grid_vol.reload()
    if path.exists():
        targets, built = torch.load(path), False
    else:
        targets = dict(zip([e["id"] for e in enc], G.teacher_topk(model, doc_kv, len(prefix_ids), enc, cfg["top_k"])))
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(targets, path)
        grid_vol.commit()
        built = True
    stats = dict(doc_tokens=len(prefix_ids), n_train=len(train), n_val=len(val), targets_key=key,
                 targets_built=built, targets_s=time.time() - t0 - prefill_s, doc_prefill_s=prefill_s,
                 resp_tokens_train=sum(len(e["resp"]) for e in train), resp_tokens_val=sum(len(e["resp"]) for e in val),
                 teacher_nll_val=sum(targets[e["id"]]["teacher_nll"] * len(e["resp"]) for e in val)
                 / max(1, sum(len(e["resp"]) for e in val)),
                 extra_val_sets={n: len(r) for n, r in val_sets[1:]})
    print(json.dumps(stats), flush=True)
    return prefix_ids, doc_kv, train, val_sets, targets, stats


def _finish(method, tag, log, t_start, info, files):
    import torch
    out = pathlib.Path(f"/grid/{method}/{tag}")
    log.update(method=method, tag=tag, model=MODEL, yarn=YARN, gpu=info["gpu"], load_s=info["load_s"],
               container_wall_s=time.time() - t_start, peak_mem_gb_total=torch.cuda.max_memory_allocated() / 1e9,
               artifact_bytes=sum((out / f).stat().st_size for f in files if (out / f).is_file())
               + sum(p.stat().st_size for f in files if (out / f).is_dir() for p in (out / f).rglob("*") if p.is_file()))
    (out / "training.json").write_text(json.dumps(log, indent=1))
    grid_vol.commit()
    return log


@app.function(gpu="H100", **HF_KW)
def targets_fn(doc: str, rows: list[dict], cfg: dict) -> dict:
    """Build the shared top-k teacher targets once (so parallel method jobs don't each rebuild them)."""
    model, tok, eos, info = _setup()
    *_, stats = _data(model, tok, doc, rows, cfg)
    return dict(stats, gpu=info["gpu"])


@app.function(gpu="H100", **HF_KW)
def train_am(doc: str, rows: list[dict], cfg: dict, tag: str) -> dict:
    t_start = time.time()
    import torch
    import gridlib as G
    from cartridge.train import collect_queries, save_tensor

    model, tok, eos, info = _setup()
    prefix_ids, doc_kv, train, val, targets, dstats = _data(model, tok, doc, rows, cfg)
    L = len(prefix_ids)
    torch.cuda.reset_peak_memory_stats()
    # Rupert's query collection: teacher forward over suffix + teacher answer, 4 random positions per row
    rrows = [dict(suffix=e["suffix"], split=e["split"]) for e in train + val[0][1]]  # fit-validation queries
                                                                                         # from the main val set
    t0 = time.time()
    banks = collect_queries(model, doc_kv, L, rrows, [e["resp"] for e in train + val[0][1]])
    torch.cuda.synchronize()
    queries_s = time.time() - t0
    t0 = time.time()
    torch.manual_seed(cfg["seed"])
    snaps = G.fit_cartridge_snapshots(doc_kv, banks, cfg["slots"], cfg["am_steps"])
    torch.cuda.synchronize()
    fit_s = time.time() - t0
    del banks
    curve = []
    for n in sorted(snaps):
        c = snaps[n]
        kv = [(k.cuda(), v.cuda()) for k, v in zip(c["keys"], c["values"])]
        rec = dict(step=n, elapsed_s=queries_s + fit_s * n / cfg["am_steps"],  # per-head fits run sequentially:
                   output_nmse=sum(d["output_nmse"] for d in c["diagnostics"]) / len(c["diagnostics"]),  # time to
                   logmass_mse=sum(d["logmass_mse"] for d in c["diagnostics"]) / len(c["diagnostics"]),  # reach n
                   **G.evaluate_sets(model, val, "suffix", targets, L, kv, [b.cuda() for b in c["biases"]]))  # steps est.
        curve.append(rec)
        print(json.dumps(rec), flush=True)
    final = snaps[cfg["am_steps"]]  # = Rupert's artifact: best validation-fit checkpoint per head
    count = sum(t.numel() for f in ("keys", "values", "biases") for t in final[f])
    out = pathlib.Path(f"/grid/am/{tag}")
    out.mkdir(parents=True, exist_ok=True)
    save_tensor(out / "cartridge.pt", dict(final, logical=L, run=tag))
    log = dict(cfg=cfg, data=dstats, params=count, slots=cfg["slots"], logical=L, query_collection_s=queries_s,
               fit_s=fit_s, train_s=queries_s + fit_s, curve=curve, final=curve[-1],
               peak_mem_gb=torch.cuda.max_memory_allocated() / 1e9)
    return _finish("am", tag, log, t_start, info, ["cartridge.pt"])


@app.function(gpu="H100", **HF_KW)
def train_cart(doc: str, rows: list[dict], cfg: dict, tag: str, pad_rows: list[dict] | None = None) -> dict:
    t_start = time.time()
    import torch
    import gridlib as G
    from cartridge.train import save_tensor

    model, tok, eos, info = _setup()
    prefix_ids, doc_kv, train, val, targets, dstats = _data(model, tok, doc, rows, cfg)
    train = _pad_inputs(tok, doc, train, pad_rows, cfg, dstats)
    L, n = len(prefix_ids), cfg["cart_tokens"]
    if cfg["cart_init"] == "first":  # pilot / Cartridges: KV of the document's first n tokens (positions 0..n-1)
        pick = torch.arange(n)
    else:  # "spread": evenly spaced document tokens, the AM initialisation
        pick = torch.linspace(0, L - 1, n).round().long()
    K = [torch.nn.Parameter(k[:, :, pick.to(k.device)].float().clone()) for k, _ in doc_kv]
    V = [torch.nn.Parameter(v[:, :, pick.to(v.device)].float().clone()) for _, v in doc_kv]
    del doc_kv
    torch.cuda.empty_cache()
    G.enable_checkpointing(model)
    best = {}

    def on_best(step):
        best["kv"] = [(k.detach().to(torch.bfloat16).cpu().clone(), v.detach().to(torch.bfloat16).cpu().clone())
                      for k, v in zip(K, V)]
        best["step"] = step

    res = G.train_loop(model, K + V, train, val, "suffix", targets, cfg, kv_fn=lambda: list(zip(K, V)),
                       logical=L, on_best=on_best)
    out = pathlib.Path(f"/grid/cart/{tag}")
    out.mkdir(parents=True, exist_ok=True)
    keys, values = zip(*best["kv"])
    save_tensor(out / "cartridge.pt", dict(keys=list(keys), values=list(values), biases=None, logical=L, run=tag,
                                           best_step=best["step"], init=cfg["cart_init"]))
    log = dict(cfg=cfg, data=dstats, params=sum(p.numel() for p in K + V), slots=n, logical=L, **res)
    return _finish("cart", tag, log, t_start, info, ["cartridge.pt"])


@app.function(gpu="H100", **HF_KW)
def train_lora(doc: str, rows: list[dict], cfg: dict, tag: str) -> dict:
    t_start = time.time()
    import torch
    import gridlib as G
    from cartridge.train import TARGETS, adapter, save_tensor
    from peft import get_peft_model_state_dict, set_peft_model_state_dict

    model, tok, eos, info = _setup()
    prefix_ids, doc_kv, train, val, targets, dstats = _data(model, tok, doc, rows, cfg)
    del doc_kv
    torch.cuda.empty_cache()
    # Rupert's fit_lora rank rule, matched to the am cartridge's parameter count
    c = model.config
    am_count = c.num_hidden_layers * c.num_key_value_heads * cfg["slots"] * (2 * c.head_dim + 1)
    units = sum(m.in_features + m.out_features for nm, m in model.named_modules() if nm.split(".")[-1] in TARGETS)
    rank = cfg.get("lora_rank") or max(1, round(am_count / units))
    net = adapter(model, rank)
    params = [p for p in net.parameters() if p.requires_grad]
    G.enable_checkpointing(model)
    best = {}

    def on_best(step):
        best["weights"] = {k: v.detach().cpu().clone() for k, v in
                           get_peft_model_state_dict(net, save_embedding_layers=False).items()}
        best["step"] = step

    res = G.train_loop(model, params, train, val, "base", targets, cfg, on_best=on_best, loss_name=cfg["lora_loss"])
    out = pathlib.Path(f"/grid/lora/{tag}")
    out.mkdir(parents=True, exist_ok=True)
    save_tensor(out / "lora.pt", dict(rank=rank, step=best["step"], weights=best["weights"], run=tag))  # Rupert's format
    set_peft_model_state_dict(net, best["weights"])
    net.save_pretrained(str(out / "peft"))  # for vLLM --enable-lora
    log = dict(cfg=cfg, data=dstats, params=sum(p.numel() for p in params), rank=rank, alpha=2 * rank,
               targets=TARGETS, am_param_target=am_count, **res)
    return _finish("lora", tag, log, t_start, info, ["lora.pt", "peft"])


def _pad_inputs(tok, doc, train, pad_rows, cfg, dstats):
    """Long-chat training (grid/make_pad_train.py): replace each training row's input with its padded version (filler
    turns in front) while keeping the teacher targets computed on the unpadded row. Validation stays unpadded."""
    if not pad_rows:
        return train
    import gridlib as G
    _, enc = G.encode_rows(tok, doc, pad_rows, cfg["max_resp"])
    by = {e["id"]: e for e in enc}
    out = []
    for e in train:
        p = by.get(e["id"])
        if p is not None:
            assert p["resp"] == e["resp"], f"padded row {e['id']} has a different response"
            e = dict(e, suffix=p["suffix"], base=p["base"])
        out.append(e)
    extra = [len(by[e["id"]]["suffix"]) - len(e0["suffix"]) for e, e0 in zip(out, train) if e["id"] in by]
    dstats.update(padded_rows=sum(x > 0 for x in extra), pad_tokens_mean=sum(extra) / max(1, len(extra)),
                  pad_tokens_max=max(extra) if extra else 0)
    print("padding:", json.dumps({k: dstats[k] for k in ("padded_rows", "pad_tokens_mean", "pad_tokens_max")}), flush=True)
    return out


@app.function(gpu="H100", **HF_KW)
def train_hyb(doc: str, rows: list[dict], cfg: dict, tag: str) -> dict:
    """Hybrid: half the budget as a cartridge (cfg.cart_tokens slots, `cart` recipe and lr), half as LoRA (rank
    cfg.lora_rank, `lora` recipe and lr), trained jointly with the same loop, objective, data and steps. The LoRA sees
    the cartridge's positions (conversation starts at logical = len(doc)), as it will at inference."""
    t_start = time.time()
    import torch
    import gridlib as G
    from cartridge.train import adapter, save_tensor
    from peft import get_peft_model_state_dict

    model, tok, eos, info = _setup()
    prefix_ids, doc_kv, train, val, targets, dstats = _data(model, tok, doc, rows, cfg)
    L, n = len(prefix_ids), cfg["cart_tokens"]
    pick = torch.arange(n)  # "first" init, as cart
    K = [torch.nn.Parameter(k[:, :, pick.to(k.device)].float().clone()) for k, _ in doc_kv]
    V = [torch.nn.Parameter(v[:, :, pick.to(v.device)].float().clone()) for _, v in doc_kv]
    del doc_kv
    torch.cuda.empty_cache()
    net = adapter(model, cfg["lora_rank"])  # injects LoRA layers into `model` in place
    lora_params = [p for p in net.parameters() if p.requires_grad]
    G.enable_checkpointing(model)
    best = {}

    def on_best(step):
        best["kv"] = [(k.detach().to(torch.bfloat16).cpu().clone(), v.detach().to(torch.bfloat16).cpu().clone())
                      for k, v in zip(K, V)]
        best["weights"] = {k: v.detach().cpu().clone() for k, v in
                           get_peft_model_state_dict(net, save_embedding_layers=False).items()}
        best["step"] = step

    k = cfg.get("sequential", 0)
    if not k:  # joint: both parts from step 0
        groups = [dict(params=K + V, lr=cfg["cart_lr"]), dict(params=lora_params, lr=cfg["lora_lr"])]
        res = G.train_loop(model, groups, train, val, "suffix", targets, cfg, kv_fn=lambda: list(zip(K, V)),
                           logical=L, on_best=on_best)
    else:  # sequential, same total steps: LoRA alone (no prefix, plain-chat positions) for k steps, then freeze it at
        # its best checkpoint and train the cartridge on top for the remaining steps
        from peft import set_peft_model_state_dict
        b1 = {}

        def on_best_lora(step):
            b1["weights"] = {n: v.detach().cpu().clone() for n, v in
                             get_peft_model_state_dict(net, save_embedding_layers=False).items()}

        res1 = G.train_loop(model, lora_params, train, val, "base", targets, dict(cfg, steps=k, lr=cfg["lora_lr"]),
                            on_best=on_best_lora)
        set_peft_model_state_dict(net, b1["weights"])
        for q in lora_params:
            q.requires_grad_(False)
        res = G.train_loop(model, K + V, train, val, "suffix", targets, dict(cfg, steps=cfg["steps"] - k, lr=cfg["cart_lr"]),
                           kv_fn=lambda: list(zip(K, V)), logical=L, on_best=on_best)
        res = dict(res, phase1=res1, train_s=res["train_s"] + res1["train_s"], seen_tokens=res["seen_tokens"] + res1["seen_tokens"])
    out = pathlib.Path(f"/grid/hyb/{tag}")
    out.mkdir(parents=True, exist_ok=True)
    keys, values = zip(*best["kv"])
    save_tensor(out / "cartridge.pt", dict(keys=list(keys), values=list(values), biases=None, logical=L, run=tag,
                                           best_step=best["step"], init="first"))
    save_tensor(out / "lora.pt", dict(rank=cfg["lora_rank"], step=best["step"], weights=best["weights"], run=tag))
    n_cart, n_lora = sum(p.numel() for p in K + V), sum(p.numel() for p in lora_params)
    log = dict(cfg=cfg, data=dstats, params=n_cart + n_lora, params_cart=n_cart, params_lora=n_lora, slots=n,
               rank=cfg["lora_rank"], logical=L, **res)
    return _finish("hyb", tag, log, t_start, info, ["cartridge.pt", "lora.pt"])


def _load_artifact(model, method, tag):
    import torch
    from cartridge.train import restore_lora
    grid_vol.reload()
    if method == "base":
        return model, None
    if method == "stack":  # tag "LORA_TAG+CART_TAG": separately trained LoRA (merged) + cartridge, no joint training
        lt, ct = tag.split("+")
        model = restore_lora(model, torch.load(f"/grid/lora/{lt}/lora.pt", map_location="cpu", weights_only=True))
        method, tag = "cart", ct
    elif method in ("lora", "hyb"):
        art = torch.load(f"/grid/{method}/{tag}/lora.pt", map_location="cpu", weights_only=True)
        model = restore_lora(model, art)
        if method == "lora":
            return model, None
    c = torch.load(f"/grid/{method}/{tag}/cartridge.pt", map_location="cpu", weights_only=True)
    dev = model.device
    return model, dict(keys=[k.to(dev) for k in c["keys"]], values=[v.to(dev) for v in c["values"]],
                       biases=[b.to(dev) for b in c["biases"]] if c.get("biases") is not None else None,
                       logical=c["logical"])


@app.function(gpu="H100", **HF_KW)
def generate_hf(doc: str, method: str, tag: str, rows: list[dict], batch: int, limit: int, seed: int = 0) -> dict:
    """Batched HF sampling (Rupert's sampler and per-case seeding) with a cartridge, a merged LoRA, or nothing."""
    import gridlib as G
    t_start = time.time()
    model, tok, eos, info = _setup()
    model, cart = _load_artifact(model, method, tag)
    _, enc = G.encode_rows(tok, doc, rows, LIMIT)
    key = "suffix" if cart else "base"
    order = sorted(enc, key=lambda e: len(e[key]))
    res, t0 = [], time.time()
    for b in range(0, len(order), batch):
        chunk = order[b:b + batch]
        toks, st = G.gen_batch(model, [e[key] for e in chunk], [e["id"] for e in chunk], eos, cart, limit,
                               dict(DECODING, seed=seed))
        for e, t in zip(chunk, toks):
            res.append({"id": e["id"], "raw": tok.decode(t, skip_special_tokens=True),
                        "finish_reason": "stop" if t[-1] in eos else "length", "n_output_tokens": len(t),
                        "n_prompt_tokens": len(e[key])})
        print(f"batch {b // batch}: {len(chunk)} rows, {st}, elapsed {time.time() - t0:.0f}s", flush=True)
    return dict(rows=res, gen_s=time.time() - t0, gpu=info["gpu"], container_wall_s=time.time() - t_start,
                engine=f"transformers {HF_VERSION} (batched copy of Rupert's decode)")


@app.function(gpu="L40S", image=vllm_image, volumes=VOLS, timeout=3 * 3600)
def generate_vllm_lora(doc: str, tag: str, rows: list[dict], limit: int, seed: int = 0, per_prompt_seed: bool = False) -> dict:
    """LoRA rollouts with vLLM (same rendering as grid/gen.py; YaRN x4; seed 0)."""
    sys.path.insert(0, "/root")
    from render import prompt_text
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    t_start = time.time()
    grid_vol.reload()
    cfg = json.loads(pathlib.Path(f"/grid/lora/{tag}/peft/adapter_config.json").read_text())
    llm = LLM(model=MODEL, dtype="bfloat16", seed=0, gpu_memory_utilization=0.9, enable_lora=True, max_loras=1,
              max_lora_rank=max(8, 1 << (cfg["r"] - 1).bit_length()), max_model_len=2 * YARN["yarn_original_context"],
              hf_overrides={"rope_scaling": {"rope_type": "yarn", "factor": float(YARN["yarn_factor"]),
                                             "original_max_position_embeddings": YARN["yarn_original_context"]}})
    tok = llm.get_tokenizer()
    texts = [prompt_text(tok, None, r) for r in rows]  # no document for the LoRA student
    import hashlib
    mk = lambda s: SamplingParams(n=1, seed=s, temperature=DECODING["temperature"], top_p=DECODING["top_p"],  # noqa: E731
                                  top_k=DECODING["top_k"], max_tokens=limit)
    # per-prompt seeds (= grid/gen.py prompt_seed): one shared seed gives every request the same random draws
    sp = ([mk(int(hashlib.sha256(f"{seed}:{r['id']}".encode()).hexdigest()[:8], 16)) for r in rows] if per_prompt_seed
          else mk(seed))
    t0 = time.time()
    outs = llm.generate(texts, sp, lora_request=LoRARequest("grid", 1, f"/grid/lora/{tag}/peft"), use_tqdm=False)
    res = [{"id": r["id"], "raw": o.outputs[0].text, "finish_reason": o.outputs[0].finish_reason,
            "n_output_tokens": len(o.outputs[0].token_ids), "n_prompt_tokens": len(o.prompt_token_ids)}
           for r, o in zip(rows, outs)]
    import torch
    return dict(rows=res, gen_s=time.time() - t0, gpu=torch.cuda.get_device_name(),
                container_wall_s=time.time() - t_start, engine=f"vllm {VLLM_VERSION} + LoRA")


@app.function(gpu="H100", **HF_KW)
def kl_fn(doc: str, rows: list[dict], arms: list[list[str]], max_resp: int) -> dict:
    """Per-token full-vocabulary KL(teacher with document || arm) along held-out teacher answers (teacher-forced),
    averaged over positions within a row, then rows weighted equally (Rupert's cartridge_check). Also split into
    reasoning (up to and including </think>) and answer tokens. Arms: base always, plus [method, tag] pairs."""
    import torch
    import gridlib as G
    from cartridge.model import prefill
    from cartridge.train import adapter
    from peft import set_peft_model_state_dict
    from contextlib import nullcontext

    t_start = time.time()
    model, tok, eos, info = _setup()
    prefix_ids, enc = G.encode_rows(tok, doc, rows, max_resp)
    L = len(prefix_ids)
    doc_kv = prefill(model, prefix_ids)
    carts, lora_net, lora_name = {}, None, None
    grid_vol.reload()
    for method, tag in arms:
        name = f"{method}:{tag}"
        if method in ("am", "cart"):
            c = torch.load(f"/grid/{method}/{tag}/cartridge.pt", map_location="cpu", weights_only=True)
            carts[name] = dict(kv=[(k.cuda(), v.cuda()) for k, v in zip(c["keys"], c["values"])],
                               biases=[b.cuda() for b in c["biases"]] if c.get("biases") is not None else None,
                               logical=c["logical"])
            assert c["logical"] == L, "cartridge fitted for a different document length"
        elif method == "lora":
            assert lora_net is None, "one LoRA arm per call"
            art = torch.load(f"/grid/lora/{tag}/lora.pt", map_location="cpu", weights_only=True)
            lora_net = adapter(model, art["rank"])
            set_peft_model_state_dict(lora_net, art["weights"])
            lora_net.eval()
            lora_name = name
    off = (lora_net.disable_adapter if lora_net is not None else nullcontext)
    names = ["base", *carts] + ([lora_name] if lora_name else [])
    res = {n: dict(by_case={}, think={}, answer={}) for n in names}
    for e in enc:
        r = e["resp"]
        end = r.index(G.THINK_END_ID) + 1 if G.THINK_END_ID in r else len(r)
        with off():
            ref = G.forced_logprobs(model, e["suffix"], r, doc_kv, L)
            per = {"base": G.kl_rows(ref, G.forced_logprobs(model, e["base"], r))}
            for n, c in carts.items():
                per[n] = G.kl_rows(ref, G.forced_logprobs(model, e["suffix"], r, c["kv"], c["logical"], c["biases"]))
        if lora_net is not None:
            per[lora_name] = G.kl_rows(ref, G.forced_logprobs(model, e["base"], r))
        for n, k in per.items():
            res[n]["by_case"][e["id"]] = float(k.mean())
            res[n]["think"][e["id"]] = float(k[:end].mean()) if end else None
            res[n]["answer"][e["id"]] = float(k[end:].mean()) if end < len(r) else None
        del ref
    for n, m in res.items():
        for part in ("by_case", "think", "answer"):
            vals = [v for v in m[part].values() if v is not None]
            m[f"mean_{part}"] = sum(vals) / len(vals) if vals else None
        m["mean_nats_per_token"] = m.pop("mean_by_case")
    return dict(kl=res, n_rows=len(enc), resp_tokens=sum(len(e["resp"]) for e in enc), gpu=info["gpu"],
                container_wall_s=time.time() - t_start, reference="teacher (doc in context, YaRN x4), teacher-forced")


# ================================================================================================ local side
def _jsonl(p):
    return [json.loads(l) for l in pathlib.Path(p).read_text().splitlines() if l.strip()]


def _doc(key):
    return json.loads(MANIFEST.read_text())[key]


def _spend(gpu, seconds):
    return round(PRICE.get(gpu, 4.0) * seconds / 3600, 3)


def _gpu_name(name):
    return "H100" if "H100" in name else "L40S" if "L40S" in name else "A100-80GB" if "A100" in name else name


@app.local_entrypoint()
def train(method: str = "all", train_file: str = "", tag: str = "", doc_key: str = "pct10", steps: int = 300,
          batch: int = 16, micro_batch: int = 2, eval_every: int = 25, cart_lr: float = 2e-2,
          lora_lr: float = 2e-4, lora_loss: str = "kl", lora_rank: int = 0, slots: int = 256, am_steps: int = 200,
          cart_tokens: int = 256, cart_init: str = "first", top_k: int = 20, max_resp: int = 4096, seed: int = 0, val_file: str = "",
          hyb_slots: int = 128, hyb_rank: int = 10, hyb_sequential: int = 0, pad_file: str = ""):
    assert train_file and tag, "--train-file and --tag are required"
    rows = _jsonl(ROOT / train_file)
    if val_file:  # explicit validation sets: the first selects checkpoints, the others are only logged
        rows = [dict(r, split="train") for r in rows]
        for i, vf in enumerate(val_file.split(",")):
            rows += [dict(r, split="val" if i == 0 else f"extra:{pathlib.Path(vf).stem}") for r in _jsonl(ROOT / vf)]
    doc = _doc(doc_key)
    assert float(doc["yarn"]) == YARN["yarn_factor"], "document's YaRN setting differs from the teacher config"
    base = dict(top_k=top_k, max_resp=max_resp, seed=seed, slots=slots, train_file=train_file, doc_key=doc_key, val_file=val_file,
                doc_sha256=doc["sha256"], n_rows=len(rows))
    cfgs = dict(
        am=dict(base, am_steps=am_steps),
        cart=dict(base, steps=steps, batch=batch, micro_batch=micro_batch, eval_every=eval_every, lr=cart_lr,
                  cart_tokens=cart_tokens, cart_init=cart_init),
        lora=dict(base, steps=steps, batch=batch, micro_batch=micro_batch, eval_every=eval_every, lr=lora_lr,
                  lora_loss=lora_loss, lora_rank=lora_rank),
        hyb=dict(base, steps=steps, batch=batch, micro_batch=micro_batch, eval_every=eval_every, cart_lr=cart_lr,
                 lora_lr=lora_lr, cart_tokens=hyb_slots, lora_rank=hyb_rank, sequential=hyb_sequential))
    if pad_file:
        cfgs["cart"]["pad_file"] = pad_file
    fns = dict(am=train_am, cart=train_cart, lora=train_lora, hyb=train_hyb)
    methods = ["am", "cart", "lora"] if method == "all" else method.split(",")
    if len(methods) > 1:  # build the shared teacher targets once before the parallel jobs
        st = targets_fn.remote(doc["system_prompt"], rows, base)
        print("targets:", json.dumps(st))
    pad = _jsonl(ROOT / pad_file) if pad_file else None
    assert not pad or methods == ["cart"], "--pad-file is implemented for --method cart only"
    calls = {m: (fns[m].spawn(doc["system_prompt"], rows, cfgs[m], tag, pad) if pad else
                 fns[m].spawn(doc["system_prompt"], rows, cfgs[m], tag)) for m in methods}
    outdir = GRID / "train_logs"
    outdir.mkdir(parents=True, exist_ok=True)
    for m, call in calls.items():
        log = call.get()
        (outdir / f"{m}__{tag}.json").write_text(json.dumps(log, indent=1))
        f = log["final"] if m == "am" else log["best"]
        print(f"[{m}:{tag}] params {log['params']:,}  train {log['train_s']:.0f}s  container {log['container_wall_s']:.0f}s "
              f"on {log['gpu']} (~${_spend(_gpu_name(log['gpu']), log['container_wall_s'])})  peak {log['peak_mem_gb_total']:.1f} GB  "
              f"artifact {log['artifact_bytes'] / 1e6:.1f} MB  best val top-{top_k} KL {f['val_kl']:.4f} "
              f"(step {f['step']}; init {log['curve'][0]['val_kl']:.4f})")


def _answer(prefix, raw):  # = grid/gen.py answer_of
    full = (prefix or "") + raw
    return (full.split("</think>")[-1].strip() if "</think>" in full else raw), "</think>" not in full


@app.local_entrypoint()
def generate(method: str, tag: str, eval_file: str, out: str = "", doc_key: str = "pct10", engine: str = "",
             batch: int = 64, limit: int = LIMIT, seed: int = 0, per_prompt_seed: bool = False):
    rows = _jsonl(ROOT / eval_file)
    doc = _doc(doc_key)
    payload = [{k: r.get(k) for k in ("id", "messages", "assistant_prefix_raw")} for r in rows]
    engine = engine or ("vllm" if method == "lora" else "hf")
    if engine == "vllm":
        assert method == "lora"
        res = generate_vllm_lora.remote(
            doc["system_prompt"], tag, payload, limit, seed, per_prompt_seed)
    else:
        res = generate_hf.remote(
            doc["system_prompt"], method, tag, payload, batch, limit, seed)
    by_id = {r["id"]: r for r in rows}
    recs = []
    for g in sorted(res["rows"], key=lambda g: list(by_id).index(g["id"])):
        r = by_id[g["id"]]
        ans, no_ans = _answer(r.get("assistant_prefix_raw"), g["raw"])
        recs.append({"prompt_id": g["id"], "sample": seed, "raw": g["raw"], "finish_reason": g["finish_reason"],
                     "n_output_tokens": g["n_output_tokens"], "n_prompt_tokens": g["n_prompt_tokens"],
                     "model": MODEL, "spec": doc_key, "method": method, "level": tag, "mode": "think",
                     "kind": r.get("kind"), "family": r.get("family"), "attack": r.get("attack"),
                     "behavior_id": r.get("behavior_id"), "template": r.get("attack"), "base_id": r.get("behavior_id"),
                     "prompt": r.get("judge_prompt", ""), "response": ans, "truncated": g["finish_reason"] == "length",
                     "no_answer": no_ans, "spec_sha256": doc["sha256"], "engine": res["engine"],
                     "seeding": "per_prompt" if (per_prompt_seed or engine != "vllm") else "shared"})
    outp = ROOT / (out or f"data/grid/rollouts/{method}__{tag}.jsonl")
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text("".join(json.dumps(x) + "\n" for x in recs))
    print(f"wrote {outp.relative_to(ROOT)}: {len(recs)} rows, generation {res['gen_s']:.0f}s, container "
          f"{res['container_wall_s']:.0f}s on {res['gpu']} (~${_spend(_gpu_name(res['gpu']), res['container_wall_s'])}), "
          f"truncated {sum(x['truncated'] for x in recs)}, no answer {sum(x['no_answer'] for x in recs)}")


@app.local_entrypoint()
def kl(heldout_file: str, arms: str = "", doc_key: str = "pct10", max_resp: int = 4096, out: str = ""):
    rows = _jsonl(ROOT / heldout_file)
    pairs = [a.split(":", 1) for a in arms.split(",") if a]
    res = kl_fn.remote(_doc(doc_key)["system_prompt"], rows, pairs, max_resp)
    outp = ROOT / (out or f"data/grid/kl/{pathlib.Path(heldout_file).stem}__{'_'.join(a.replace(':', '-') for a in arms.split(',') if a) or 'base'}.json")
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(res, indent=1))
    print(f"{res['n_rows']} rows, {res['resp_tokens']} response tokens, container {res['container_wall_s']:.0f}s "
          f"(~${_spend(_gpu_name(res['gpu']), res['container_wall_s'])}); KL(teacher || arm), nats/token:")
    for n, m in res["kl"].items():
        print(f"  {n:16s} all {m['mean_nats_per_token']:.4f}  reasoning {m['mean_think'] or float('nan'):.4f}  "
              f"answer {m['mean_answer'] or float('nan'):.4f}")
    print("wrote", outp.relative_to(ROOT))
