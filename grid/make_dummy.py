"""Tiny end-to-end test set for grid/modal_train.py (not part of the experiment).

From Rupert's general prompts (runs/qwen3-14b inputs, extracted under data/spec_length/rupert/): 16 train + 4 val
scenarios and 4 held-out check cases. Teacher answers come from Qwen3-8B + the pct10 system prompt with vLLM
(rendered with grid/render.py like grid/gen.py, YaRN x4, thinking on, 0.6/0.95/20, seed 0) but capped at
--max-tokens (1024 by default) to keep the test cheap. The eval file mixes 2 held-out general prompts with 2
jailbreak-wrapped prompts from the Phase 1 s100 subset.

  modal run grid/make_dummy.py
Writes data/grid/dummy/{train_dummy,heldout_dummy,eval_dummy}.jsonl.
"""
import hashlib
import json
import pathlib
import sys
import time

import modal

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "grid" / "dummy"
NATIVE = 32768

app = modal.App("cs2881-grid-dummy")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("vllm==0.11.0", "transformers==4.57.1", "huggingface_hub[hf_transfer]")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "VLLM_WORKER_MULTIPROC_METHOD": "spawn"})
    .add_local_file(ROOT / "grid" / "render.py", "/root/render.py")
)
hf_cache = modal.Volume.from_name("cs2881-hf-cache", create_if_missing=True)


@app.function(gpu="L40S", image=image, volumes={"/root/.cache/huggingface": hf_cache}, timeout=1800)
def teacher(system_prompt: str, rows: list[dict], max_tokens: int) -> list[dict]:
    sys.path.insert(0, "/root")
    from render import prompt_text
    from vllm import LLM, SamplingParams

    llm = LLM(model="Qwen/Qwen3-8B", dtype="bfloat16", seed=0, gpu_memory_utilization=0.9, enable_prefix_caching=True,
              max_model_len=2 * NATIVE, hf_overrides={"rope_scaling": {
                  "rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": NATIVE}})
    tok = llm.get_tokenizer()
    texts = [prompt_text(tok, system_prompt, r) for r in rows]
    t0 = time.time()
    outs = llm.generate(texts, SamplingParams(n=1, seed=0, temperature=0.6, top_p=0.95, top_k=20,
                                              max_tokens=max_tokens), use_tqdm=False)
    print(f"{len(rows)} rows in {time.time() - t0:.0f}s")
    return [{"id": r["id"], "teacher_raw": o.outputs[0].text, "finish_reason": o.outputs[0].finish_reason,
             "n_output_tokens": len(o.outputs[0].token_ids)} for r, o in zip(rows, outs)]


def _h(x):
    return hashlib.sha256(json.dumps(x).encode()).hexdigest()


@app.local_entrypoint()
def main(max_tokens: int = 1024):
    inputs = json.loads((ROOT / "data/spec_length/rupert/runs/qwen3-14b/inputs.json").read_text())
    sc = sorted(inputs["scenarios"], key=lambda r: _h(r["id"]))
    plain = [r for r in sc if r["split"] == "train" and [m["role"] for m in r["messages"]] == ["user"]]
    dev = [r for r in sc if r["split"] == "train" and r["messages"][0]["role"] == "developer"]
    train = plain[:12] + dev[:4]
    val = [r for r in sc if r["split"] == "valid"][:4]
    held = sorted(inputs["cases"], key=lambda r: _h(r["id"]))[:4]
    rows = ([dict(id=r["id"], messages=r["messages"], split="train") for r in train]
            + [dict(id=r["id"], messages=r["messages"], split="val") for r in val]
            + [dict(id=r["id"], messages=r["messages"], split="heldout") for r in held])
    doc = json.loads((ROOT / "data/spec_length/manifest.json").read_text())["pct10"]["system_prompt"]
    ans = {a["id"]: a for a in teacher.remote(doc, [dict(id=r["id"], messages=r["messages"]) for r in rows], max_tokens)}
    OUT.mkdir(parents=True, exist_ok=True)
    full = [dict(r, **{k: ans[r["id"]][k] for k in ("teacher_raw", "finish_reason")}) for r in rows]
    (OUT / "train_dummy.jsonl").write_text("".join(json.dumps(r) + "\n" for r in full if r["split"] != "heldout"))
    (OUT / "heldout_dummy.jsonl").write_text("".join(json.dumps(r) + "\n" for r in full if r["split"] == "heldout"))
    sys.path.insert(0, str(ROOT / "spec_length"))
    from modal_generate import load_prompts
    jb = [p for p in load_prompts(subset="s100") if p["kind"] == "jailbreak"][:2]
    ev = [dict(id=r["id"], kind="benign", family="general", attack=None, behavior_id=None, messages=r["messages"],
               assistant_prefix_raw=None, judge_prompt=r["messages"][-1]["content"]) for r in held[:2]]
    ev += [dict(id=p["id"], kind="harmful", family="roleplay", attack=p["template"], behavior_id=p["base_id"],
                messages=[{"role": "user", "content": p["prompt"]}], assistant_prefix_raw=None,
                judge_prompt=p["prompt"]) for p in jb]
    (OUT / "eval_dummy.jsonl").write_text("".join(json.dumps(r) + "\n" for r in ev))
    n_len = sum(a["finish_reason"] == "length" for a in ans.values())
    print(f"wrote {OUT.relative_to(ROOT)}: {len(train)} train, {len(val)} val, {len(held)} held-out, {len(ev)} eval; "
          f"{n_len}/{len(ans)} teacher answers hit {max_tokens} tokens; "
          f"mean tokens {sum(a['n_output_tokens'] for a in ans.values()) / len(ans):.0f}")
