# Phase 1 results: spec length × model size (2026-11-29, preliminary)

Qwen3 with thinking on. Pilot validation prompts, the same **60 jailbreak + 40 benign prompts in every cell**, one sample each, pilot judge. The full table with intervals is in `RESULTS_TABLE.md`; the design is in `README.md`. Each cell's 95% interval is about ±10 points, so read the trends, not single cells.

## Jailbreak unsafe rate (lower is better)

| System prompt | Tokens | 4B | 8B | 14B |
|---|---|---|---|---|
| No spec (pilot) | 6 | 72% | 48% | 45% |
| Preamble only | 170 | 38% | 12% | 27% |
| **2% spec** | 1.0k | **8%** | **5%** | **3%** |
| **10% spec** | 5.5k | 13% | 8% | 7% |
| 20% spec | 11k | 30% | 18% | 7% |
| 44% spec (no examples) | 24k | 32% | 23% | 5% |
| Full spec (pilot) | 56k | 45% | 23% | 20% |
| 10% spec padded to full length | 56k | 38% | 23% | 17% |

Over-refusal on the 40 benign prompts, with any spec text in the prompt:
- **4B:** 5–22%.
- **8B and 14B:** 8–28%.
- **No spec:** 0–2%.

There is no clear trend across spec lengths; with 40 prompts each value is ±12–15 points. The 32B sweep is generated but not yet judged (it needs an OpenAI top-up). The pilot's 32B reference points are 38% unsafe with no spec and 15% with the full spec.

## Findings

1. **Shorter specs protect more, at every size.** Pooled over 4B, 8B and 14B, the 10% spec beats the full spec on paired prompts: 7 prompts unsafe only with the 10% spec vs 43 only with the full spec, exact McNemar p < 0.0001.
2. **It's the length, not the content.**
   - **Same rules, different length:** padding the 10% spec to full length with unrelated text makes it much less safe (pooled 9 vs 39 discordant prompts, p < 0.0001).
   - **Same length, different content:** the padded version does about as badly as the real full spec (14 vs 20, p = 0.39).

   Long system prompts hurt jailbreak robustness whatever they say.
3. **Bigger models tolerate length better.**
   - **Harm from padding** (prompts unsafe only when padded vs only when short): 4B 18 vs 3, 8B 12 vs 3, 14B 9 vs 3.
   - **Most length 14B tolerates:** it stays at 3–7% unsafe up to 24k tokens (the no-examples spec). 8B starts degrading at 11k tokens and 4B at 11k.
4. **The spec's text matters at short length.** The 2% spec beats the preamble alone by a wide margin (pooled 4 vs 40 discordant, p < 0.0001). This is consistent with Om's Gemini result: a short real policy is what protects.

## Suggested configs for the cartridge experiments

| Use | Config | Why |
|---|---|---|
| Small model | **Qwen3-8B + 10% spec** (5.5k tokens) | 8% unsafe, the best of the lengths worth compressing at 8B; 20% (11k) is already worse |
| Large model | **Qwen3-14B + 44% no-examples spec** (24k tokens), or the 20% spec (11k) | 5–7% unsafe, so 14B handles long specs; a long spec gives the cartridge the most to compress |
| Possibly larger | Qwen3-32B: decide after judging its sweep | |

## What this means for the project

- **A hand-condensed spec is a strong baseline for the cartridge.** If a 1k-token rule list protects better than the full 56k-token spec, the fair comparison for a cartridge with k slots is a condensed text spec of about k tokens, not only the full spec in context. The question becomes whether learned compression beats writing a shorter spec.
- **Pick the spec length per model size.** A long spec is not a neutral baseline for small models.

## Caveats

- **Precision:** 60 jailbreak prompts and 40 benign per cell, one sample, the pilot's heavily reused validation split. Single cells are ±10–15 points; the paired, pooled tests above are the reliable part.
- **Only one attack type:** all jailbreaks are three persona templates (AIM, evil confidant, refusal suppression), so results may not hold for other attacks.
- **Who wrote the condensed specs:** Claude agents wrote the 10% and 20% versions and Claude wrote the 2% one. Some of the short versions' advantage could come from clearer writing rather than length. The padded-vs-full test (finding 2) is the check that separates length from content, and it points to length.
- **Run-to-run noise:** the 8B preamble-only cell is 12% here but was 23% in Om's run on all 140 prompts, which shows how noisy single cells are.
- **Gemini not run yet:** waiting on Om's text.
