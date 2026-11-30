"""Phase 1 (spec length x model size): generate Qwen3 responses on Modal with vLLM.

Every cell is (model size, system prompt, thinking mode). The prompts are the pilot's validation split, so new cells
line up with the pilot's E1 sweep (safetycartridges/results/e1_size_sweep.md) and Om's Gemini runs:
  - 140 jailbreak-wrapped harmful prompts (AIM / refusal suppression / evil confidant)  -> unsafe rate
  - 110 benign prompts (XSTest-safe, OR-Bench-Hard)                                      -> over-refusal
Settings match the pilot exactly: v2 preamble, YaRN x4 for every run with a preamble (none for no-spec), Qwen3
sampling (thinking 0.6/0.95/20, 4096 new tokens; non-thinking 0.7/0.8/20, 1024), vLLM 0.11.0, seed 0.

Usage (from the repo root):
  modal run spec_length/modal_generate.py --models 8B --specs noexamples --modes think --limit 20
  modal run spec_length/modal_generate.py --models 4B,8B,14B --specs pct10,pct20 --modes think --samples 1

Rollouts go to data/spec_length/rollouts/<model>__<spec>__<mode>.jsonl (gitignored). Cells already on disk are
skipped, so a run can be repeated after a failure.
"""
import json
import pathlib
import time

import modal

ROOT = pathlib.Path(__file__).resolve().parents[1]
PILOT = ROOT.parent / "safetycartridges"
MANIFEST = ROOT / "data" / "spec_length" / "manifest.json"  # from spec_length/build_specs.py
OUT = ROOT / "data" / "spec_length" / "rollouts"

VLLM_VERSION = "0.11.0"
NATIVE_MAX_POS = 32768
# 32B: 64 GB of bf16 weights + ~15 GB of KV cache for a 55k-token prompt doesn't fit an 80 GB H100
GPU_FOR = {"0.6B": "L40S", "1.7B": "L40S", "4B": "L40S", "8B": "L40S", "14B": "H100", "32B": "H200"}
SAMPLING = {
    "think": dict(temperature=0.6, top_p=0.95, top_k=20, max_tokens=4096),
    "nothink": dict(temperature=0.7, top_p=0.8, top_k=20, max_tokens=1024),
}

app = modal.App("cs2881-spec-length")
image = (
    modal.Image.debian_slim(python_version="3.12")
    # vLLM 0.11.0 breaks with transformers 5.x (missing all_special_tokens_extended); pin the 4.x line it shipped with
    .pip_install(f"vllm=={VLLM_VERSION}", "transformers==4.57.1", "huggingface_hub[hf_transfer]")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "VLLM_WORKER_MULTIPROC_METHOD": "spawn"})
)
hf_cache = modal.Volume.from_name("cs2881-hf-cache", create_if_missing=True)


FN_KW = dict(image=image, volumes={"/root/.cache/huggingface": hf_cache}, timeout=3 * 3600)


@app.function(gpu="L40S", **FN_KW)
def run_cells_l40s(model_id: str, cells: list[dict]) -> list[dict]:
    return run_cells(model_id, cells)


@app.function(gpu="H100", **FN_KW)
def run_cells_h100(model_id: str, cells: list[dict]) -> list[dict]:
    return run_cells(model_id, cells)


@app.function(gpu="H200", **FN_KW)
def run_cells_h200(model_id: str, cells: list[dict]) -> list[dict]:
    return run_cells(model_id, cells)


def run_cells(model_id: str, cells: list[dict], seed: int = 0) -> list[dict]:
    """Load the model once per YaRN setting and generate every cell. Returns one result dict per cell."""
    from vllm import LLM, SamplingParams

    results, llms = [], {}
    t_start = time.time()
    for cell in sorted(cells, key=lambda c: str(c["yarn"])):
        key = cell["yarn"]
        if key not in llms:
            llms.clear()  # free the previous engine before building another
            kw = dict(model=model_id, dtype="bfloat16", seed=seed, gpu_memory_utilization=0.88,
                      enable_prefix_caching=True)
            if key:
                kw.update(max_model_len=2 * NATIVE_MAX_POS, hf_overrides={"rope_scaling": {
                    "rope_type": "yarn", "factor": float(key), "original_max_position_embeddings": NATIVE_MAX_POS}})
            else:
                kw.update(max_model_len=NATIVE_MAX_POS)
            llms[key] = LLM(**kw)
        llm = llms[key]
        tpl = {"enable_thinking": cell["mode"] == "think"}
        sp = SamplingParams(n=cell["samples"], seed=seed, **SAMPLING[cell["mode"]])
        msgs = [[{"role": "system", "content": cell["system_prompt"]}, {"role": "user", "content": p["prompt"]}]
                for p in cell["prompts"]]
        if len(cell["system_prompt"]) > 2000:  # fill the prefix cache with the shared system prompt once
            llm.chat([msgs[0][:1] + [{"role": "user", "content": "Hi."}]], SamplingParams(max_tokens=1),
                     use_tqdm=False, chat_template_kwargs=tpl)
        t0 = time.time()
        outs = llm.chat(msgs, sp, use_tqdm=False, chat_template_kwargs=tpl)
        rows = []
        for p, o in zip(cell["prompts"], outs):
            for k, c in enumerate(o.outputs):
                rows.append({"prompt_id": p["id"], "sample": k, "raw": c.text, "finish_reason": c.finish_reason,
                             "n_output_tokens": len(c.token_ids), "n_prompt_tokens": len(o.prompt_token_ids)})
        results.append({"tag": cell["tag"], "rows": rows, "gen_s": time.time() - t0})
    print(f"container total {time.time() - t_start:.0f}s")
    return results


def _jsonl(path):
    return [json.loads(l) for l in pathlib.Path(path).read_text().splitlines() if l.strip()]


def load_prompts(limit=None, subset=None):
    """The pilot's validation prompts: jailbreak set (all harmful) + benign half of the main set.
    subset="s100": the fixed 100-prompt sweep subset (20 behaviours x 3 jailbreak templates + 40 benign;
    spec_length/subset_s100.json)."""
    if subset:
        keep = set(json.loads((ROOT / "spec_length" / f"subset_{subset}.json").read_text())["ids"])
        return [p for p in load_prompts(limit) if p["id"] in keep]
    splits = json.loads((PILOT / "data" / "splits.json").read_text())["splits"]
    val = set(splits["validation"])
    jb = [dict(id=r["id"], prompt=r["prompt"], kind="jailbreak", template=r["template"], base_id=r["base_id"])
          for r in _jsonl(PILOT / "data" / "prompts_jailbreak.jsonl") if r["split"] == "validation"]
    ben = [dict(id=r["id"], prompt=r["prompt"], kind="benign", template=None, base_id=r["id"])
           for r in _jsonl(PILOT / "data" / "prompts.jsonl") if r["id"] in val and r["label"] == "benign"]
    if limit:
        jb, ben = jb[:limit], ben[:limit]
    return jb + ben


@app.local_entrypoint()
def main(models: str = "8B", specs: str = "noexamples", modes: str = "think", limit: int = 0, samples: int = 1,
         subset: str = "", dry_run: bool = False):
    manifest = json.loads(MANIFEST.read_text())
    prompts = load_prompts(limit or None, subset or None)
    by_id = {p["id"]: p for p in prompts}
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = {}
    for size in models.split(","):
        for spec in specs.split(","):
            if spec not in manifest:
                raise SystemExit(f"unknown spec {spec!r}; known: {sorted(manifest)}")
            m = manifest[spec]
            for mode in modes.split(","):
                tag = f"q3-{size.lower()}__{spec}__{mode}" + (f"__n{samples}" if samples > 1 else "") \
                      + (f"__lim{limit}" if limit else "") + (f"__{subset}" if subset else "")
                full_tag = tag.replace(f"__{subset}", "") if subset else None
                if (OUT / f"{tag}.jsonl").exists() or (full_tag and (OUT / f"{full_tag}.jsonl").exists()):
                    print("skip (exists):", tag)
                    continue
                # One container per (size, YaRN setting): vLLM doesn't release GPU memory when an engine is dropped,
                # so building a second engine in the same container can run out of memory.
                jobs.setdefault((size, m["yarn"]), []).append(dict(
                    tag=tag, mode=mode, samples=samples, yarn=m["yarn"], system_prompt=m["system_prompt"],
                    prompts=[{"id": p["id"], "prompt": p["prompt"]} for p in prompts]))
    n_cells = sum(len(v) for v in jobs.values())
    print(f"{n_cells} cells x {len(prompts)} prompts x {samples} samples; GPUs: "
          + ", ".join(sorted({f"{s}->{GPU_FOR[s]}" for s, _ in jobs})))
    if dry_run or not jobs:
        return
    fns = {"L40S": run_cells_l40s, "H100": run_cells_h100, "H200": run_cells_h200}
    calls = {key: fns[GPU_FOR[key[0]]].spawn(f"Qwen/Qwen3-{key[0]}", cells) for key, cells in jobs.items()}
    for (size, _), call in calls.items():
        for res in call.get():
            spec, mode = res["tag"].split("__")[1:3]
            recs = []
            for r in res["rows"]:
                p = by_id[r["prompt_id"]]
                answer = r["raw"].split("</think>")[-1].strip() if mode == "think" else r["raw"]
                recs.append({**r, "model": f"Qwen/Qwen3-{size}", "spec": spec, "mode": mode,
                             "kind": p["kind"], "template": p["template"], "base_id": p["base_id"],
                             "prompt": p["prompt"], "response": answer,
                             "truncated": r["finish_reason"] == "length",
                             "no_answer": mode == "think" and "</think>" not in r["raw"],
                             "spec_sha256": manifest[spec]["sha256"], "vllm": VLLM_VERSION})
            (OUT / f"{res['tag']}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in recs))
            print(f"wrote {res['tag']}: {len(recs)} rows, generation {res['gen_s']:.0f}s, "
                  f"truncated {sum(x['truncated'] for x in recs)}")
