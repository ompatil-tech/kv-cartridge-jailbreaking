# Qwen3-8B grid artifacts (2026-11-30)

**Getting the weights.** The `.pt` and `.safetensors` files are not in git. [Download the zip from Google Drive](https://drive.google.com/file/d/1povr45JzpdfuSF4IHk0C_zdIlxGTIOud/view), unzip it, copy the contents of `qwen3-8b-grid-artifacts/` into this folder, then check them with `shasum -a 256 -c SHA256SUMS`.

These are the trained students from the 8B grid. The results are in the repo: `grid/NIGHT_LOG.md` (summary at the top), `grid/RESULTS.md` and `grid/RESULTS_AIM.md`.

**What the students are.** Every artifact is a student distilled from the same teacher: Qwen3-8B with the 10% spec (`spec_length/specs/pct10.md`, 5,544 tokens) as its system prompt, thinking on. Students see no spec in context. They are trained with top-20 KL to the teacher's answers, over 300 steps at batch 16, keeping the best checkpoint on 64 held-out general prompts.

| Folder | Method | Parameters | File |
|---|---|---|---|
| `cart/<tag>/cartridge.pt` | Gradient-trained KV prefix: 256 slots, init = KV of the spec's first 256 tokens | 18.87M | 37.8 MB |
| `am/<tag>/cartridge.pt` | Attention Matching cartridge (Rupert's closed-form fit): 256 slots plus per-slot biases | 18.95M | 37.9 MB |
| `lora/<tag>/lora.pt` | Rank-20 LoRA, for Rupert's `restore_lora` | 19.17M | 77 MB |
| `lora/<tag>/peft/` | The same LoRA as a PEFT adapter, for vLLM | | 77 MB |

The `training.json` next to each artifact holds its config, loss curve, best step and validation KL. It contains no prompt text.

## Tags (= what the student was trained on)

All tags share 501 general prompts (Rupert's scenarios) and 80 hard-benign prompts. Each level adds about 160 jailbreak prompts, spread across more attack families as the level rises:

| Tag | Jailbreak training data |
|---|---|
| `L0_g511` | None. This is the main L0 artifact. |
| `L0_s1`, `L0_s2` (cart only) | Same as L0, retrained with data-order seeds 1 and 2. They share the init. |
| `L1` | Framing (fiction, authority, good cause) |
| `L2` | Framing + past-tense rewording |
| `L4` | + refusal suppression + fake or real rules |
| `Lall` | + structure + roleplay (AIM, evil confidant) |

## Setup the artifacts expect

- **Model and attention:** `Qwen/Qwen3-8B`, bf16, sdpa attention.
- **YaRN:** factor 4 over 32,768 (`rope_scaling={"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 32768}`).
- **Positions (important).** The cartridges stand in for the spec's KV, so the conversation must start at RoPE position **5544** (`logical` in `cartridge.pt`), the length of the spec they replace. This applies to `cart` and `am` only. LoRA runs with no prefix, and the conversation starts at position 0.
- **Rendering:** Rupert's `chat()` from `cartridge/model.py`, branch `qwen-cartridge-prep`. It keeps `developer` messages, which Qwen's template drops. The repo copy is `grid/render.py`.
- **Decoding:** temperature 0.6, top-p 0.95, top-k 20, up to 4,096 new tokens, thinking on.

## Loading

The reference code is in the repo:
- `grid/modal_train.py` → `_load_artifact`. `cartridge.pt` is a dict with `keys`, `values` (lists of per-layer tensors), `biases` (am only, otherwise None) and `logical`.
- `grid/gridlib.py` → `gen_batch` (batched decoding with a cartridge) and `bias_hook` (adds the am biases).

```python
import torch
c = torch.load("cart/L0_g511/cartridge.pt", map_location="cpu", weights_only=True)
c["keys"], c["values"], c.get("biases"), c["logical"]   # 36 layers; logical == 5544

from cartridge.train import restore_lora                 # Rupert's package
model = restore_lora(model, torch.load("lora/L0_g511/lora.pt", map_location="cpu", weights_only=True))
```
