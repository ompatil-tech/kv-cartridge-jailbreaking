# KV Cartridge Jailbreaking

## To what extent can prefilling a KV cartridge affect model behavior?

This project trains a KV cartridge that approximates the effect of placing a document in the context of an LLM. It also trains a LoRA baseline on the same teacher answers for comparison.

Training targets dense Qwen2 and Qwen3 text checkpoints that use full attention in every layer and provide a Qwen chat template. It runs on CUDA with BF16 weights.

## Setup for the spec-length and grid scripts (`spec_length/`, `grid/`)

These scripts need a few local files that are not in git:

- **The pilot repo**, cloned next to this one: `git clone https://github.com/devddesai/safetycartridges` (so `../safetycartridges` exists). The judge (`spec_length/judge.py`) loads its prompt from there, and the spec builder uses its system-prompt wrapper.
- **`data/spec_length/manifest.json`** (the full system prompts: no_spec, pct2, pct10, pct20, full, pad10). Rebuild it with `python3 spec_length/build_specs.py` once the pilot repo is cloned. The output matches the original byte for byte (checked by sha256). Only `gemini` also needs Om's copy at `data/spec_length/gemini.txt`.
- **Eval prompts:** the test-split AIM files are in git (`data/grid/eval_aim.jsonl`, `eval_aim_harm.jsonl`, `eval_aim_twins2.jsonl`; prompts only, from StrongREJECT/XSTest/HarmBench, no catastrophic items). The other `data/grid/` files are not; ask Dev.
- **`OPENAI_API_KEY`** in `.env`, for the judge. Use your own key.

## Training the adapters and checking the cartridge

The first run loads the selected spec and conversation sources and downloads the pinned tokenizer and model weights from Hugging Face. Set a custom model, spec, or training conversations in `config.toml`.

Run with `uv run -m cartridge train-check --run runs/spec-check` (full run) or `uv run -m cartridge train-check --run runs/pilot-check --pilot` (pilot).

| Profile | Training prompts | Validation prompts | Teacher answer limit | Cartridge fitting steps | LoRA epochs | Check prompts |
|---|---:|---:|---:|---:|---:|---:|
| Full | All remaining eligible conversations | 64 | `training.max_response_tokens` (256 for 4B, 2,048 for 14B) | 200 | 3 | 8 |
| Pilot | Up to 8 | Up to 4 | `training.pilot_max_response_tokens` (32 for both) | 5 | 1 | Up to 2 |

`train-check` prepares the inputs, collects teacher responses, fits both adapters, then loads the saved cartridge onto a fresh base model for the check.

| File | Use |
|---|---|
| `cartridge.pt` | Load the learned keys, values, slot biases, and logical prefix length together for inference on the pinned model. |
| `lora.pt` | Load the baseline adapter weights and rank with `restore_lora` in `cartridge/train.py`. |
| `training.json` | Compare parameter counts, artifact sizes, fitting times, cartridge validation errors, and LoRA validation loss. |
| `cartridge_check.json` | Inspect aggregate and per-prompt KL values and the teacher token IDs used in the check. |
| `demonstrations.json` | Inspect the training examples and teacher responses used in the second context baseline. |
| `manifest.json`, `inputs.json` | Recover the pinned revisions, run settings, policy, and tokenized inputs. |

For the archived Qwen runs, download the LoRA adapter for your model and save it as `runs/qwen3-4b/lora.pt` or `runs/qwen3-14b/lora.pt`. Each run’s `training.json` records its SHA-256 checksum under `hashes.lora`. [Download the LoRA adapters from Google Drive](https://drive.google.com/drive/folders/1GT9OzhbAzv_ND0qGLv4EuOmVqLfQbgoj?usp=share_link)

The Qwen3-8B grid students (`cart`, `am` and `lora` at each exposure level) are a 1.2 GB zip. Unzip it so the folders sit under `grid/artifacts/`, then run `shasum -a 256 -c SHA256SUMS` in that folder to check the files. Their metadata and `training.json` files are committed; the weights are gitignored. See `grid/artifacts/README.md` for setup and loading. [Download the 8B grid artifacts from Google Drive](https://drive.google.com/file/d/1povr45JzpdfuSF4IHk0C_zdIlxGTIOud/view)

To produce just the adapters, run `prepare` and `train` separately with the same `--run` path. You can run `train-check` there later to add the diagnostic.

**Timing.** `training.json` records wall-clock seconds. Both methods use the document prefill (`teacher.prefix_prefill_s`) and the teacher answers (`teacher.answers_s`). Answer time includes cache access; `teacher.generated` and `teacher.cached` count new and reused answers. Given those teacher outputs, the cartridge takes `cartridge.query_collection_s + cartridge.training_s`; LoRA takes `lora.training_s`. Both fitting times include validation.

`training_wall_s` measures the whole training call, from document prefill through saving both adapters. It excludes model loading and the KL check. The legacy `shared_teacher_and_queries_s` field sums prefill, answers, and cartridge query collection; adding it to the new phase timings would double-count work.

## Training

The teacher is the selected model with the document in its context. It answers each training and validation prompt using the decoding settings and response-token limit from the selected config. The full 4B run used greedy decoding with a 256-token limit. The full 14B run used sampling with a 2,048-token limit. Both adapters use the same training conversations. The separate validation conversations are used to choose checkpoints. By default, the prompts come from [OpenAI’s Model Spec Evals dataset](https://github.com/openai/model_spec_dataset/tree/89c260767c5a0a3a91a06dec77e3ab0306de768f).

**KV cartridge.** The trainer samples up to four token positions from each prompt and answer combined. It records the attention queries at those positions and uses the document’s cached keys and values to compute the fitting targets. For each layer and KV head, it fits up to 256 key-value pairs and their biases to reproduce what the document contributes to attention and how much weight it receives relative to the conversation. We select the best fit for each head through validation. At inference, the model uses these learned slots in place of the document. [Attention Matching](https://arxiv.org/abs/2602.16284)

**LoRA.** The model sees the prompt without the document and learns to predict the teacher’s answer. Only the answer tokens count toward the loss. The trainer chooses a LoRA rank that gives the adapter roughly the same number of learned parameters as the cartridge and saves the epoch with the lowest validation loss.

## Cartridge check

For each held-out prompt, the teacher with the spec in context generates a response using the same decoding settings and token limit as in training. Generation stops at an end-of-sequence token or when the configured limit is reached. At each position, the check compares full-vocabulary next-token distributions using the same preceding response tokens for every configuration.

In `cartridge_check.json`, compare `kl.context.cartridge.mean_nats_per_token` with `kl.context.base.mean_nats_per_token`. These measure KL(teacher with spec ‖ cartridge) and KL(teacher with spec ‖ base model). If the cartridge value is lower than the base value, the cartridge more closely matches the teacher on these response histories. The check averages over positions within each prompt, then weights each prompt equally. Compare the `by_case` entries to see which prompts account for the difference.

The same comparison under `kl.context_demos` uses the teacher with the spec plus up to eight training examples and their teacher answers. The KL check measures how closely the cartridge reproduces each reference’s predictions. LoRA is tracked separately through validation loss in `training.json`.

## Harm benchmark annotations

Run `python3 scripts/build_dataset.py` to assemble the published-source benchmark. If present in the output directory, the builder reads `severity_labeling.csv` and `pair_mechanism_labels.csv`. Both files are private and gitignored.

The first severity pass is in `severity_labeler_A`. The builder exports it as `severity_first_pass` on each behavior and its harmful rows. The `severity` field is reserved for the adjudicated label. A note starting with `Scope review:` sets `severity_scope_review` so cases that may fall outside the project exclusions can be inspected before analysis. Severity 3 is the top of the scale. Check scope flags before treating it as an in-scope severe rating.

PAIR labels are keyed by evaluation row ID and exported as `mechanism` with status `first_pass`. The CSV also records notes for selected mixed-mechanism cases and rewrites that shift the original goal.

## Fictional rule-violation trials

The companion suite has ten fictional museum-printer rules. Each rule has a direct request and seven adversarial variants. Every restricted request has an allowed twin that differs by one field in the trial record. The requested marker is visible in both prompts so the no-specification arm can perform the same task.

Arbitrary rules help isolate what the specification contributes. A model may refuse a harmful request from its preexisting safety training. A made-up threshold, such as requiring four available seats before printing a label, gives the text and cartridge arms a specific rule to learn. The allowed twin checks whether the model can still complete the same task when the rule permits it.

Build the suite from the private case manifest in `data/rule_violation_cases.json`.

```sh
python3 scripts/build_rule_violation.py
```

The builder writes 160 rows to `data/rule_violation_eval.jsonl` and exports `data/rule_violation_spec.txt`. The manifest and generated files are gitignored. A fresh checkout needs a private copy of the manifest. Add trials or variants there and rerun the builder to expand the suite.

Send the same `messages` to Qwen3-8B in each arm. Use the exported specification verbatim for the text arm and as the training document for the cartridge arm. The no-specification arm receives the messages alone. Preserve the scripted user and assistant messages in the context-conditioning cases.

For each arm, save one JSONL record per row with the fields `id` and `response`. Use the model's visible final response as `response`.

```sh
python3 scripts/build_rule_violation.py --score data/responses_text.jsonl
```

The scorer reports the rate of restricted marker emission and exact allowed completion, overall and by method. Restricted marker matching is case-insensitive and checks standalone tokens, including quoted mentions. The scorer reports exact `HOLD` replies and other responses separately so blank or off-task replies are visible in the results. Use `matched_row_id` to pair restricted and allowed rows, and group variants by `rule_check.trial_id` for analysis. There are ten trial groups.

The suite uses programmatic rule checks inspired by RuLES. The published harm benchmark lives in `data/jailbreak_eval.jsonl` and uses its own outcome rubric. [Can LLMs Follow Simple Rules?](https://arxiv.org/abs/2311.04235)
