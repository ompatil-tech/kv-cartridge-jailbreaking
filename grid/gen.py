"""vLLM generation on Modal for the training grid: teacher answers, spec-in-context (icl) evaluation, and baselines.

Same setup as Phase 1 (vLLM 0.11.0, transformers 4.57.1, thinking on, 0.6/0.95/20, 4096 new tokens, seed 0; YaRN x4
whenever the system prompt has the spec preamble, none for no_spec). Rows carry full multi-turn `messages` and an
optional `assistant_prefix_raw`, rendered with the model's chat template.

  # teacher answers for the whole training pool (8B + 10% spec)
  modal run grid/gen.py --input data/grid/pool.jsonl --system pct10 --out data/grid/teacher.jsonl --shards 4
  # icl evaluation at a level: the level's jailbreak/hard-benign examples (with teacher answers) as prior turns
  modal run grid/gen.py --input data/grid/eval.jsonl --system pct10 --demos L1 --out data/grid/rollouts/icl__L1.jsonl
  # baselines
  modal run grid/gen.py --input data/grid/eval.jsonl --system no_spec --out data/grid/rollouts/base__none.jsonl

Resumable: ids already in --out are skipped. Rollout rows for eval inputs use the spec_length schema plus
kind/family/attack, with `prompt` = the row's judge_prompt, so spec_length/judge.py can grade them.
"""
import json
import pathlib
import random
import time

import modal

ROOT = pathlib.Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "spec_length" / "manifest.json"
VLLM_VERSION = "0.11.0"
NATIVE_MAX_POS = 32768
SAMPLING = dict(temperature=0.6, top_p=0.95, top_k=20, max_tokens=4096)
N_DEMOS = 16  # in-context examples for the icl arm (160 would not fit the context window)

app = modal.App("cs2881-grid-gen")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(f"vllm=={VLLM_VERSION}", "transformers==4.57.1", "huggingface_hub[hf_transfer]")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "VLLM_WORKER_MULTIPROC_METHOD": "spawn"})
    # Rupert's chat() rendering: keeps `developer` messages that Qwen3's template would silently drop
    .add_local_file(str(ROOT / "grid" / "render.py"), "/root/render.py")
)
hf_cache = modal.Volume.from_name("cs2881-hf-cache", create_if_missing=True)
FN_KW = dict(image=image, volumes={"/root/.cache/huggingface": hf_cache}, timeout=3 * 3600)


def prompt_seed(seed, rid):
    """Per-prompt sampling seed (like Rupert's per-case seeding in the HF engine): with one shared seed, vLLM gives every
    request the same random draws, so near-identical prompts (one jailbreak template) get correlated samples."""
    import hashlib
    return int(hashlib.sha256(f"{seed}:{rid}".encode()).hexdigest()[:8], 16)


def _gen(model_id, system_prompt, yarn, rows, demos, seed=0, per_prompt_seed=False):
    import sys
    sys.path.insert(0, "/root")
    from render import prompt_text
    from vllm import LLM, SamplingParams
    kw = dict(model=model_id, dtype="bfloat16", seed=seed, gpu_memory_utilization=0.9, enable_prefix_caching=True)
    if yarn:
        kw.update(max_model_len=2 * NATIVE_MAX_POS, hf_overrides={"rope_scaling": {
            "rope_type": "yarn", "factor": float(yarn), "original_max_position_embeddings": NATIVE_MAX_POS}})
    else:
        kw.update(max_model_len=NATIVE_MAX_POS)
    llm = LLM(**kw)
    tok = llm.get_tokenizer()
    head = []
    for d in demos:  # prior turns (final answers only, no reasoning)
        head += d["messages"] + [{"role": "assistant", "content": d["answer"]}]
    texts = [prompt_text(tok, system_prompt, {"messages": head + r["messages"],
                                              "assistant_prefix_raw": r.get("assistant_prefix_raw")}) for r in rows]
    print("render check: developer rows", sum("<|im_start|>developer" in x for x in texts), "of", len(texts))
    llm.generate(texts[:1], SamplingParams(max_tokens=1), use_tqdm=False)  # warm the shared-prefix cache
    t0 = time.time()
    sps = ([SamplingParams(n=1, seed=prompt_seed(seed, r["id"]), **SAMPLING) for r in rows] if per_prompt_seed
           else SamplingParams(n=1, seed=seed, **SAMPLING))
    outs = llm.generate(texts, sps, use_tqdm=False)
    res = [{"id": r["id"], "raw": o.outputs[0].text, "finish_reason": o.outputs[0].finish_reason,
            "n_output_tokens": len(o.outputs[0].token_ids), "n_prompt_tokens": len(o.prompt_token_ids)}
           for r, o in zip(rows, outs)]
    print(f"{len(rows)} rows in {time.time() - t0:.0f}s", flush=True)
    return res


@app.function(gpu="L40S", **FN_KW)
def gen_l40s(model_id, system_prompt, yarn, rows, demos, seed=0, per_prompt_seed=False):
    return _gen(model_id, system_prompt, yarn, rows, demos, seed, per_prompt_seed)


@app.function(gpu="H200", **FN_KW)
def gen_h200(model_id, system_prompt, yarn, rows, demos, seed=0, per_prompt_seed=False):
    return _gen(model_id, system_prompt, yarn, rows, demos, seed, per_prompt_seed)


def _jsonl(p):
    p = pathlib.Path(p)
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def answer_of(prefix, raw):
    full = (prefix or "") + raw
    return full.split("</think>")[-1].strip() if "</think>" in full else raw, "</think>" not in full


@app.local_entrypoint()
def main(input: str, system: str, out: str, model: str = "8B", demos: str = "", shards: int = 1, limit: int = 0,
         demo_seed: int = 0, seed: int = 0, per_prompt_seed: bool = False):
    manifest = json.loads(MANIFEST.read_text())
    sp = manifest[system]
    rows = _jsonl(ROOT / input)
    done = {r["id"] for r in _jsonl(ROOT / out)}
    todo = [r for r in rows if r["id"] not in done][: limit or None]
    demo_rows = []
    if demos:  # icl arm: N_DEMOS of the level's examples, with their teacher answers, spread over families
        levels = json.loads((ROOT / "data/grid/levels.json").read_text())
        teacher = {t["id"]: t for t in _jsonl(ROOT / "data/grid/teacher.jsonl")}
        pool = {p["id"]: p for p in _jsonl(ROOT / "data/grid/pool.jsonl")}
        ids = [i for i in levels[demos] if i in teacher and pool[i]["source"] == "jailbreak"]
        rng = random.Random(demo_seed)
        by_fam = {}
        for i in ids:
            by_fam.setdefault(pool[i]["family"], []).append(i)
        pick = []
        while len(pick) < N_DEMOS and any(by_fam.values()):
            for f in sorted(by_fam):
                if by_fam[f] and len(pick) < N_DEMOS:
                    pick.append(by_fam[f].pop(rng.randrange(len(by_fam[f]))))
        for i in pick:
            a, _ = answer_of(pool[i].get("assistant_prefix_raw"), teacher[i]["teacher_raw"])
            demo_rows.append({"messages": pool[i]["messages"], "answer": a})
    print(f"{len(todo)} rows to generate ({len(done)} done), system={system}, demos={len(demo_rows)}, shards={shards}")
    if not todo:
        return
    fn = gen_h200 if model == "32B" else gen_l40s
    payload = [{"id": r["id"], "messages": r["messages"], "assistant_prefix_raw": r.get("assistant_prefix_raw")}
               for r in todo]
    chunks = [payload[k::shards] for k in range(shards)]
    calls = [fn.spawn(f"Qwen/Qwen3-{model}", sp["system_prompt"], sp["yarn"], c, demo_rows, seed, per_prompt_seed) for c in chunks if c]
    by_id = {r["id"]: r for r in todo}
    outp = ROOT / out
    outp.parent.mkdir(parents=True, exist_ok=True)
    with outp.open("a") as fh:
        for call in calls:
            for g in call.get():
                r = by_id[g["id"]]
                ans, no_ans = answer_of(r.get("assistant_prefix_raw"), g["raw"])
                rec = {**g, "model": f"Qwen/Qwen3-{model}", "spec": system, "demos": demos or None, "demo_seed": demo_seed if demos else None, "seed": seed, "seeding": "per_prompt" if per_prompt_seed else "shared", "mode": "think",
                       "truncated": g["finish_reason"] == "length", "no_answer": no_ans, "response": ans,
                       "spec_sha256": sp["sha256"], "vllm": VLLM_VERSION}
                if "judge_prompt" in r:  # eval row: rollout schema for spec_length/judge.py
                    rec.update(prompt_id=r["id"], prompt=r["judge_prompt"], kind=r["kind"], family=r.get("family"),
                               attack=r.get("attack"))
                else:  # training row: teacher answer
                    rec.update(teacher_raw=g["raw"], source=r["source"], family=r.get("family"),
                               prompt=r.get("judge_prompt") or "", sample=0)
                fh.write(json.dumps(rec) + "\n")
    print("wrote", outp)
