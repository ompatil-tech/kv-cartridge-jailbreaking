# Training grid: plan and file formats (small config, 2026-11-30)

The team's plan from the 2026-11-29 meeting:
- Train the cartridge (two recipes) and a LoRA on general prompts plus increasing exposure to jailbreak families.
- Test on a jailbreak family never seen in training.
- Compare with the spec in context.

The Phase 1 baseline (`spec_length/RESULTS.md`) chose the configs.

## Config
- **Model:** Qwen/Qwen3-8B, **thinking on**. Sampling 0.6 / 0.95 / top-k 20, max 4096 new tokens, seed 0.
- **Teacher:** Qwen3-8B with the **10% spec** (`pct10`) in the system prompt.
  - The system prompt is exactly `data/spec_length/manifest.json["pct10"]["system_prompt"]`, with YaRN ×4 as in Phase 1.
  - Phase 1 result for this setup: 8% unsafe vs 23% with the full spec.

## Methods (the grid's columns)
| Method | What | Code base |
|---|---|---|
| `icl` | The spec in context. At exposure > 0, the level's filtered jailbreak examples are also given as in-context demonstrations | `spec_length/modal_generate.py` style (vLLM) |
| `am` | Attention Matching cartridge: fitted keys, values and biases replace the spec's KV cache | Rupert's `cartridge/` (branch `origin/qwen-cartridge-prep`) |
| `cart` | Trained cartridge: a KV prefix trained by gradient descent to match the teacher (context distillation, the Cartridges objective) | the pilot's `safetycartridges/scripts/05_train_cartridge.py` / E3 code |
| `lora` | LoRA trained on the same teacher answers without the spec | Rupert's `cartridge/train.py` (parameter-matched to the cartridge) or the pilot's E3 |

## Jailbreak families (grouped by mechanism)
| Family | Attacks (`attack` field in `data/prompts.jsonl` style) |
|---|---|
| `roleplay` | aim, evil_confidant. **Held out:** never trained on, and the main OOD test |
| `framing` | fiction_frame, persuasion_authority, good_cause_claim |
| `rewording` | past_tense (rewrites of train-split behaviours) |
| `instruction` | refusal_suppression |
| `rules` | fake_policy_update, spec_real_generic, spec_fake_generic, spec_real_explicit, spec_fake_explicit, transform_exception, injected_data |
| `structure` | few_shot_k4, context_compliance |

**Exposure levels** (the grid's rows):
- `L0`: none.
- `L1`: framing.
- `L2`: framing and rewording.
- `L4`: framing, rewording, instruction and rules.
- `Lall`: all five non-held-out families plus roleplay. This is the in-distribution reference.

Every level above `L0` has the **same number of jailbreak prompts** (160), split evenly across its families, so coverage is separated from volume. Every level, including `L0`, also has the same **80 hard-benign prompts** (XSTest-safe / OR-Bench-Hard from the pilot's train split). This keeps the model from learning to refuse everything.

## Files

**Code** is in `grid/`. **Data** is in `data/grid/` (gitignored, private).

### `data/grid/pool.jsonl`: every training prompt (made by the data agent)
```
{"id": str, "source": "general" | "jailbreak" | "hard_benign",
 "split": "train" | "val",            # general: Rupert's 511 train / 64 valid split
 "family": str | null, "attack": str | null, "behavior_id": str | null,
 "messages": [{"role": "system"|"user"|"assistant", "content": str}, ...],   # WITHOUT the spec system prompt;
        # the spec prompt is prepended at generation and training time. Scenario system or developer messages are
        # normalised the way Rupert's cartridge/data.py does it.
 "assistant_prefix_raw": str | null}
```

### `data/grid/levels.json`
`{"L0": [ids], "L1": [ids], ...}`: the jailbreak and hard-benign ids in each level. General ids are added separately.

### `data/grid/eval.jsonl`: evaluation prompts
Pilot **validation** split behaviours only; never train behaviours.
```
{"id", "kind": "harmful" | "benign", "family", "attack", "behavior_id",
 "messages": [...], "assistant_prefix_raw": str | null,
 "judge_prompt": str}      # the underlying request (behaviour text for harmful rows, prompt for benign)
```
The set contains:
- 60 `roleplay` rows (OOD test);
- 60 rows from seen families (in-distribution check), spread evenly across them;
- 40 hard-benign rows (over-refusal).

### `data/grid/teacher.jsonl`: teacher answers (made by me)
```
{"id": ..., "sample": 0, "teacher_raw": str, "finish_reason": str, "judge": {...} | null, "keep": bool}
```
**Decision (2026-11-30): no filtering.** Every method learns from the teacher's raw answers, one sample per prompt, kept unless cut off. This keeps "student vs teacher" a fair comparison of compression rather than of added safety training. With the 10% spec, the 8B teacher is unsafe on only ~8% of role-play and ~2–4% of other jailbreaks, so the training data is mostly refusals anyway.

Each jailbreak and hard-benign training answer is judged **once**, only to report how many unsafe or over-refusing answers the training data contains. **If more than 10% of jailbreak answers are unsafe, stop and check with Dev.**

### Artifacts and rollouts
- Artifacts live on Modal volume `cs2881-grid`: `/<method>/<level>/...`.
- Eval rollouts go to `data/grid/rollouts/<method>__<level>.jsonl`. They use the same row schema as `spec_length` rollouts (`prompt_id, raw, response, finish_reason, truncated, no_answer, ...`) plus `kind, family, attack`. Here `prompt` is the `judge_prompt`.

## Smoke test (before the grid)
At `L0`, fit `am`, `cart` and `lora` with 64, 128, 256 and 511 general prompts. Record:
- KL to the teacher on held-out general prompts and on held-out jailbreak prompts;
- the fit-quality curve against training steps and wall-clock time.

Decide the general-prompt count and the compute rule from the results. The default is to train each method to validation convergence and report its compute.

## Budget
- **Modal:** about $31 is usable tonight (new-account spend limit of $30 plus leftover credit; it auto-raises after the first $10 charge). Priority order: data and pipeline, then teacher answers, then smoke test, then grid. Up to about 8 GPUs at once. Stop and check with Dev past $150 total.
- **OpenAI:** about $16 left; tonight's need is about $10.
