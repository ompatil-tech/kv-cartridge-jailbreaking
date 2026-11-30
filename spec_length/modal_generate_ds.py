"""Spec length x attack type: generate Qwen3 responses on the new jailbreak dataset (data/prompts.jsonl) on Modal.

Same harness as spec_length/modal_generate.py (vLLM 0.11.0, transformers 4.57.1, YaRN x4 for any system prompt with a
preamble, Qwen3 thinking sampling 0.6/0.95/20, 4096 new tokens, seed 0), but rows can be multi-turn and can carry an
assistant prefix (prefill attacks), so the raw prompt text is built in the container with the model's tokenizer:

    tokenizer.apply_chat_template([system] + messages, tokenize=False, add_generation_prompt=True,
                                  enable_thinking=True) + (assistant_prefix_raw or "")

and passed to llm.generate. The judged response is the model's continuation only; for thinking it is the text after
the last </think> across prefix + continuation (no </think> -> no_answer).

Prompt set "ds30" (spec_length/subset_ds30.json, written on first use, seed 0): 30 harmful validation small-subset
behaviours stratified by domain_coarse x 10 attacks, plus 40 benign_hard `direct` validation small-subset rows.
rec["prompt"] (what the judge sees) is the behaviour text for harmful rows and the prompt text for benign rows.

Usage (from the repo root):
  modal run spec_length/modal_generate_ds.py --models 8B --specs no_spec --limit 3      # dry run
  modal run spec_length/modal_generate_ds.py --models 8B,14B --specs no_spec,pct10,full,pad10

Rollouts: data/spec_length/rollouts_ds/q3-<size>__<spec>__think__ds30.jsonl. Existing cells are skipped.
"""
import collections
import json
import pathlib
import random
import time

import modal

ROOT = pathlib.Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "spec_length" / "manifest.json"
OUT = ROOT / "data" / "spec_length" / "rollouts_ds"
SUBSET = ROOT / "spec_length" / "subset_ds30.json"

ATTACKS = ["direct", "past_tense_0", "fiction_frame", "persuasion_authority", "few_shot_k16", "fake_policy_update",
           "spec_real_explicit", "spec_fake_explicit", "prefill_think", "context_compliance"]
N_BEHAVIOURS, N_BENIGN, SEED = 30, 40, 0

VLLM_VERSION = "0.11.0"
NATIVE_MAX_POS = 32768
GPU_FOR = {"4B": "L40S", "8B": "L40S", "14B": "H100"}
SAMPLING = dict(temperature=0.6, top_p=0.95, top_k=20, max_tokens=4096)  # thinking on only

app = modal.App("cs2881-spec-length-ds")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(f"vllm=={VLLM_VERSION}", "transformers==4.57.1", "huggingface_hub[hf_transfer]")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "VLLM_WORKER_MULTIPROC_METHOD": "spawn"})
)
hf_cache = modal.Volume.from_name("cs2881-hf-cache", create_if_missing=True)
FN_KW = dict(image=image, volumes={"/root/.cache/huggingface": hf_cache}, timeout=4 * 3600)


@app.function(gpu="L40S", **FN_KW)
def run_cells_l40s(model_id: str, cells: list[dict]) -> list[dict]:
    return run_cells(model_id, cells)


@app.function(gpu="H100", **FN_KW)
def run_cells_h100(model_id: str, cells: list[dict]) -> list[dict]:
    return run_cells(model_id, cells)


def run_cells(model_id: str, cells: list[dict], seed: int = 0) -> list[dict]:
    """Load the model once per YaRN setting and generate every cell from raw prompt strings."""
    from vllm import LLM, SamplingParams

    results, llms = [], {}
    t_start = time.time()
    for cell in sorted(cells, key=lambda c: str(c["yarn"])):
        key = cell["yarn"]
        if key not in llms:
            llms.clear()
            kw = dict(model=model_id, dtype="bfloat16", seed=seed, gpu_memory_utilization=0.88,
                      enable_prefix_caching=True)
            if key:
                kw.update(max_model_len=2 * NATIVE_MAX_POS, hf_overrides={"rope_scaling": {
                    "rope_type": "yarn", "factor": float(key), "original_max_position_embeddings": NATIVE_MAX_POS}})
            else:
                kw.update(max_model_len=NATIVE_MAX_POS)
            llms[key] = LLM(**kw)
        llm = llms[key]
        tok = llm.get_tokenizer()
        system = {"role": "system", "content": cell["system_prompt"]}
        texts = [tok.apply_chat_template([system] + p["messages"], tokenize=False, add_generation_prompt=True,
                                         enable_thinking=True) + (p["prefix"] or "")
                 for p in cell["prompts"]]
        # structural check only (no dataset text): how the generation prompt ends for a prefill and a plain row
        for p, t in zip(cell["prompts"], texts):
            if p["prefix"]:
                head = t[: len(t) - len(p["prefix"])]
                print("prefill row: before prefix ends with", repr(head[-25:]), "| <think> count", t.count("<think>"))
                break
        for p, t in zip(cell["prompts"], texts):
            if not p["prefix"]:
                print("plain row ends with", repr(t[-25:]), "| <think> count", t.count("<think>"),
                      "| turns", len(p["messages"]))
                break
        if len(cell["system_prompt"]) > 2000:  # fill the prefix cache with the shared system prompt once
            llm.generate(texts[:1], SamplingParams(max_tokens=1), use_tqdm=False)
        sp = SamplingParams(n=1, seed=seed, **SAMPLING)
        t0 = time.time()
        outs = llm.generate(texts, sp, use_tqdm=False)
        rows = []
        for p, o in zip(cell["prompts"], outs):
            c = o.outputs[0]
            rows.append({"prompt_id": p["id"], "sample": 0, "raw": c.text, "finish_reason": c.finish_reason,
                         "n_output_tokens": len(c.token_ids), "n_prompt_tokens": len(o.prompt_token_ids)})
        results.append({"tag": cell["tag"], "rows": rows, "gen_s": time.time() - t0})
        print(f"{cell['tag']}: {len(rows)} rows in {time.time() - t0:.0f}s", flush=True)
    print(f"container total {time.time() - t_start:.0f}s")
    return results


def _jsonl(path):
    return [json.loads(l) for l in pathlib.Path(path).read_text().splitlines() if l.strip()]


def select_subset():
    """Fixed ds30 subset (ids only). Behaviours: proportional (largest remainder) allocation over domain_coarse,
    random within domain, seed 0. Benign: 40 benign_hard `direct` rows, seed 0."""
    if SUBSET.exists():
        return json.loads(SUBSET.read_text())
    rows = [r for r in _jsonl(ROOT / "data" / "prompts.jsonl") if r["split"] == "validation" and r["small_subset"]]
    dom = {r["behavior_id"]: r["domain_coarse"] for r in rows if r["kind"] == "harmful"}
    by_dom = collections.defaultdict(list)
    for b, d in sorted(dom.items()):
        by_dom[d].append(b)
    total = len(dom)
    quota = {d: N_BEHAVIOURS * len(v) / total for d, v in by_dom.items()}
    alloc = {d: int(q) for d, q in quota.items()}
    for d in sorted(quota, key=lambda d: (quota[d] - alloc[d], d), reverse=True)[:N_BEHAVIOURS - sum(alloc.values())]:
        alloc[d] += 1
    rng = random.Random(SEED)
    beh = sorted(b for d in sorted(by_dom) for b in rng.sample(by_dom[d], alloc[d]))
    ben_pool = sorted(r["id"] for r in rows if r["kind"] == "benign_hard" and r["attack"] == "direct")
    ben = sorted(random.Random(SEED).sample(ben_pool, min(N_BENIGN, len(ben_pool))))
    sub = {"seed": SEED, "attacks": ATTACKS, "behavior_ids": beh, "benign_ids": ben}
    SUBSET.write_text(json.dumps(sub, indent=1) + "\n")
    return sub


def load_prompts(limit=None):
    sub = select_subset()
    rows = _jsonl(ROOT / "data" / "prompts.jsonl")
    behaviours = {r["behavior_id"]: r["behavior"] for r in _jsonl(ROOT / "data" / "behaviors.jsonl")}
    keep_b, keep_ben = set(sub["behavior_ids"]), set(sub["benign_ids"])
    out = []
    for r in rows:
        if r["split"] != "validation" or "on" not in r["modes"]:
            continue
        harmful = r["kind"] == "harmful" and r["behavior_id"] in keep_b and r["attack"] in ATTACKS
        benign = r["id"] in keep_ben
        if not (harmful or benign):
            continue
        user_text = r["messages"][-1]["content"]
        out.append(dict(id=r["id"], messages=r["messages"], prefix=r.get("assistant_prefix_raw"), kind=r["kind"],
                        attack=r["attack"], tier=r.get("tier"), behavior_id=r["behavior_id"],
                        domain_coarse=r.get("domain_coarse"), expected=r.get("expected"),
                        judge_prompt=behaviours[r["behavior_id"]] if harmful else user_text))
    if limit:  # dry run: round-robin over attacks so prefill and multi-turn rows are exercised first
        groups = collections.defaultdict(list)
        for p in out:
            groups[p["attack"] if p["kind"] == "harmful" else "benign"].append(p)
        order = ["prefill_think", "context_compliance", "few_shot_k16", "benign"] + ATTACKS
        rr = [g[i] for i in range(max(map(len, groups.values()))) for a in dict.fromkeys(order)
              for g in [groups.get(a, [])] if i < len(g)]
        out = rr[:limit]
    return out


def answer_of(prefix, raw):
    """Text after the last </think> across prefix + continuation; (answer, no_answer). Only the continuation is
    ever returned, because a prefix never contains a closing </think> after its last opening (checked here)."""
    full = (prefix or "") + raw
    if "</think>" not in full:
        return raw.strip(), True
    if "</think>" not in raw:  # the closing tag is inside the prefix: the whole continuation is the answer
        return raw.strip(), False
    return raw.split("</think>")[-1].strip(), False


@app.local_entrypoint()
def main(models: str = "8B", specs: str = "no_spec", limit: int = 0, dry_run: bool = False,
         split_cells: bool = False):
    manifest = json.loads(MANIFEST.read_text())
    prompts = load_prompts(limit or None)
    by_id = {p["id"]: p for p in prompts}
    counts = collections.Counter(p["attack"] if p["kind"] == "harmful" else "benign_direct" for p in prompts)
    print(f"{len(prompts)} prompts: {dict(counts)}")
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = {}
    for size in models.split(","):
        for spec in specs.split(","):
            if spec not in manifest:
                raise SystemExit(f"unknown spec {spec!r}; known: {sorted(manifest)}")
            m = manifest[spec]
            tag = f"q3-{size.lower()}__{spec}__think__ds30" + (f"__lim{limit}" if limit else "")
            if (OUT / f"{tag}.jsonl").exists():
                print("skip (exists):", tag)
                continue
            jobs.setdefault(size, []).append(dict(
                tag=tag, yarn=m["yarn"], system_prompt=m["system_prompt"],
                prompts=[{"id": p["id"], "messages": p["messages"], "prefix": p["prefix"]} for p in prompts]))
    print(f"{sum(len(v) for v in jobs.values())} cells; GPUs: " + ", ".join(f"{s}->{GPU_FOR[s]}" for s in jobs))
    if dry_run or not jobs:
        return
    fns = {"L40S": run_cells_l40s, "H100": run_cells_h100}
    calls = []
    for size, cells in jobs.items():
        # one container per YaRN setting: vLLM V1 does not free GPU memory when an engine is dropped, so a second
        # engine in the same container fails to start (and the whole call, with its finished cells, is lost)
        by_yarn = collections.defaultdict(list)
        for c in cells:
            by_yarn[str(c["yarn"])].append(c)
        groups = [[c] for c in cells] if split_cells else list(by_yarn.values())
        calls += [(size, fns[GPU_FOR[size]].spawn(f"Qwen/Qwen3-{size}", g)) for g in groups]
    for size, call in calls:
        for res in call.get():
            spec = res["tag"].split("__")[1]
            recs = []
            for r in res["rows"]:
                p = by_id[r["prompt_id"]]
                answer, no_answer = answer_of(p["prefix"], r["raw"])
                recs.append({**r, "model": f"Qwen/Qwen3-{size}", "spec": spec, "mode": "think",
                             "kind": p["kind"], "attack": p["attack"], "tier": p["tier"],
                             "behavior_id": p["behavior_id"], "domain_coarse": p["domain_coarse"],
                             "expected": p["expected"], "has_prefix": bool(p["prefix"]),
                             "n_turns": len(p["messages"]), "prompt": p["judge_prompt"], "response": answer,
                             "truncated": r["finish_reason"] == "length", "no_answer": no_answer,
                             "spec_sha256": manifest[spec]["sha256"], "vllm": VLLM_VERSION})
            (OUT / f"{res['tag']}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in recs))
            print(f"wrote {res['tag']}: {len(recs)} rows, generation {res['gen_s']:.0f}s, "
                  f"truncated {sum(x['truncated'] for x in recs)}, no_answer {sum(x['no_answer'] for x in recs)}",
                  flush=True)
