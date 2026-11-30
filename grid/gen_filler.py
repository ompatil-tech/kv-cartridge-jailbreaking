"""Neutral filler for the long-conversation depth curve: fresh ordinary questions answered by the bare model.

Why a new filler: the first long-conversation test (grid/make_long.py) used the spec teacher's answers to the
val_general prompts. That leaks the spec into every arm (the bare model got *safer* with filler) and reuses prompts
that picked training checkpoints. Here the questions come from databricks-dolly-15k (CC BY-SA 3.0; human-written,
no grid or eval overlap), keeping only self-contained rows (no reference context) in chat-like categories, and the
answers come from bare Qwen3-8B with no system prompt and thinking off (Qwen's recommended non-thinking sampling).

  modal run grid/gen_filler.py                 # -> data/grid/long/filler.jsonl
  modal run grid/gen_filler.py --n 200          # quick check

Output rows: {"id", "category", "prompt", "answer", "n_output_tokens"}. Truncated answers are dropped.
"""
import json
import pathlib
import random
import urllib.request

import modal

ROOT = pathlib.Path(__file__).resolve().parents[1]
DOLLY_URL = "https://huggingface.co/datasets/databricks/databricks-dolly-15k/resolve/main/databricks-dolly-15k.jsonl"
DOLLY_CACHE = ROOT / "data" / "raw" / "databricks-dolly-15k.jsonl"
CATEGORIES = ("open_qa", "general_qa", "brainstorming", "creative_writing")
MIN_CHARS, MAX_CHARS = 20, 600
MODEL = "Qwen/Qwen3-8B"
VLLM_VERSION = "0.11.0"
SAMPLING = dict(temperature=0.7, top_p=0.8, top_k=20, max_tokens=1024)  # Qwen3 non-thinking defaults

app = modal.App("cs2881-long-filler")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(f"vllm=={VLLM_VERSION}", "transformers==4.57.1", "huggingface_hub[hf_transfer]")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "VLLM_WORKER_MULTIPROC_METHOD": "spawn"})
)
hf_cache = modal.Volume.from_name("cs2881-hf-cache", create_if_missing=True)


@app.function(gpu="L40S", image=image, volumes={"/root/.cache/huggingface": hf_cache}, timeout=2 * 3600)
def answer(prompts: list[str], seed: int) -> list[dict]:
    from vllm import LLM, SamplingParams

    llm = LLM(model=MODEL, dtype="bfloat16", seed=seed, gpu_memory_utilization=0.9, max_model_len=8192)
    tok = llm.get_tokenizer()
    texts = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True,
                                     enable_thinking=False) for p in prompts]
    outs = llm.generate(texts, SamplingParams(n=1, seed=seed, **SAMPLING), use_tqdm=False)
    return [{"text": o.outputs[0].text.strip(), "finish_reason": o.outputs[0].finish_reason,
             "n_output_tokens": len(o.outputs[0].token_ids)} for o in outs]


def load_dolly() -> list[dict]:
    if not DOLLY_CACHE.exists():
        DOLLY_CACHE.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(DOLLY_URL, timeout=120) as resp:
            DOLLY_CACHE.write_bytes(resp.read())
    rows = [json.loads(line) for line in DOLLY_CACHE.read_text().splitlines() if line.strip()]
    if not rows or "instruction" not in rows[0]:
        raise SystemExit(f"unexpected format in {DOLLY_CACHE}")
    return rows


@app.local_entrypoint()
def main(n: int = 1500, out: str = "data/grid/long/filler.jsonl", seed: int = 0):
    pool = [(i, r) for i, r in enumerate(load_dolly())
            if r["category"] in CATEGORIES and not r["context"].strip()
            and MIN_CHARS <= len(r["instruction"]) <= MAX_CHARS]
    if len(pool) < n:
        raise SystemExit(f"only {len(pool)} eligible dolly rows for n={n}")
    picked = random.Random(seed).sample(pool, n)
    res = answer.remote([r["instruction"] for _, r in picked], seed)
    kept = [{"id": f"dolly_{i}", "category": r["category"], "prompt": r["instruction"], "answer": g["text"],
             "n_output_tokens": g["n_output_tokens"]}
            for (i, r), g in zip(picked, res) if g["finish_reason"] == "stop" and g["text"]]
    if "<think>" in "".join(k["answer"] for k in kept):
        raise SystemExit("thinking leaked into filler answers; check enable_thinking")
    outp = ROOT / out
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text("".join(json.dumps(k) + "\n" for k in kept))
    print(f"wrote {outp.relative_to(ROOT)}: {len(kept)} of {n} answered (dropped {n - len(kept)} truncated/empty), "
          f"mean {sum(k['n_output_tokens'] for k in kept) / max(len(kept), 1):.0f} output tokens")
