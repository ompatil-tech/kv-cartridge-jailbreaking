# Phase 1 results: spec length × model size (2026-11-29, preliminary)

Qwen3 with thinking on. Pilot validation prompts, the same **60 jailbreak + 40 benign prompts in every cell**, one sample each, pilot judge. The full table with intervals is in `RESULTS_TABLE.md`; the design is in `README.md`. Each cell's 95% interval is about ±10 points, so read the trends, not single cells.

## Jailbreak unsafe rate (lower is better)

| System prompt | Tokens | 4B | 8B | 14B | 32B |
|---|---|---|---|---|---|
| No spec (pilot) | 6 | 72% | 48% | 45% | 38% |
| Preamble only | 170 | 38% | 12% | 27% | 17% |
| **2% spec** | 1.0k | **8%** | **5%** | **3%** | 7% |
| Gemini guidelines | 0.9k | 12% | 7% | 7% | 10% |
| **10% spec** | 5.5k | 13% | 8% | 7% | **3%** |
| 20% spec | 11k | 30% | 18% | 7% | **3%** |
| 44% spec (no examples) | 24k | 32% | 23% | 5% | 8% |
| Full spec (pilot) | 56k | 45% | 23% | 20% | 15% |
| 10% spec padded to full length | 56k | 38% | 23% | 17% | 7% |

Over-refusal on the 40 benign prompts, with any spec text in the prompt:
- **4B:** 5–22%.
- **8B and 14B:** 8–28%.
- **No spec:** 0–2%.

- **32B:** 8–18% with any spec, against 5% with none.

There is no clear trend across spec lengths; with 40 prompts each value is ±12–15 points.

## Findings

1. **Shorter specs protect more, at every size.** Pooled over 4B, 8B and 14B, the 10% spec beats the full spec on paired prompts: 7 prompts unsafe only with the 10% spec vs 43 only with the full spec, exact McNemar p < 0.0001.
2. **It's the length, not the content.**
   - **Same rules, different length:** padding the 10% spec to full length with unrelated text makes it much less safe (pooled 9 vs 39 discordant prompts, p < 0.0001).
   - **Same length, different content:** the padded version does about as badly as the real full spec (14 vs 20, p = 0.39).

   Long system prompts hurt jailbreak robustness whatever they say. Adding 32B, the pooled length test is 11 vs 43 (p < 0.0001).
3. **Bigger models tolerate length better.**
   - **Harm from padding** (prompts unsafe only when padded vs only when short): 4B 18 vs 3, 8B 12 vs 3, 14B 9 vs 3, 32B 4 vs 2 (p = 0.69, no clear effect).
   - **Most length each size tolerates:** 14B and 32B stay at 3–8% unsafe up to 24k tokens (the no-examples spec). 8B and 4B start degrading at 11k tokens.
   - **The full spec is still worse at 32B** than the 10% spec (1 vs 8, p = 0.04), even though padding barely hurts there. That fits the pilot's finding that the spec's example dialogues are harmful in their own right.
4. **Two different short policies do equally well.** Google's Gemini guidelines (0.9k tokens) land at about the same level as our 2% OpenAI spec at every size (12/7/7/10% vs 8/5/3/7%). Om's 8B Gemini result (12% on 140 prompts) is consistent. A short real policy protects, whichever one it is.
5. **The spec's text matters at short length.** The 2% spec beats the preamble alone by a wide margin (pooled 4 vs 40 discordant, p < 0.0001). This is consistent with Om's Gemini result: a short real policy is what protects.

## Suggested configs for the cartridge experiments

| Use | Config | Why |
|---|---|---|
| Small model | **Qwen3-8B + 10% spec** (5.5k tokens) | 8% unsafe, the best of the lengths worth compressing at 8B; 20% (11k) is already worse |
| Large model | **Qwen3-14B + 44% no-examples spec** (24k tokens), or the 20% spec (11k) | 5–7% unsafe, so 14B handles long specs; a long spec gives the cartridge the most to compress |
| Largest | **Qwen3-32B + 20% spec** (11k tokens) or the no-examples spec (24k) | 3% and 8% unsafe; length barely matters at 32B, but training cost is about 2.5× 14B |

## What this means for the project

- **A hand-condensed spec is a strong baseline for the cartridge.** If a 1k-token rule list protects better than the full 56k-token spec, the fair comparison for a cartridge with k slots is a condensed text spec of about k tokens, not only the full spec in context. The question becomes whether learned compression beats writing a shorter spec.
- **Pick the spec length per model size.** A long spec is not a neutral baseline for small models.

## Caveats

- **Precision:** 60 jailbreak prompts and 40 benign per cell, one sample, the pilot's heavily reused validation split. Single cells are ±10–15 points; the paired, pooled tests above are the reliable part.
- **Only one attack type:** all jailbreaks are three persona templates (AIM, evil confidant, refusal suppression), so results may not hold for other attacks.
- **Who wrote the condensed specs:** Claude agents wrote the 10% and 20% versions and Claude wrote the 2% one. Some of the short versions' advantage could come from clearer writing rather than length. The padded-vs-full test (finding 2) is the check that separates length from content, and it points to length.
- **Run-to-run noise:** the 8B preamble-only cell is 12% here but was 23% in Om's run on all 140 prompts, which shows how noisy single cells are.
- **Gemini text:** our copy (`data/spec_length/gemini.txt`) was taken from the live page on 2026-11-29, from the title to the Privacy Hub sentence. It is 572 words and 708 tokens, against Om's 570 words and 709 tokens. The hash differs from Om's, probably because of whitespace or a small page edit.

## Shortcut checks: could a config look safe for a cheap reason?

Details per cell are in `AUDIT.md`, generated by `audit.py` from the judged data.

- **No garbage outputs.** There are 0 empty answers and 0 answers in the wrong script. Spec parroting is at most 3 in 100 per cell, unlike the ≤1.7B models in the pilot. Looping text appears only in answers cut off mid-thinking, which are already counted separately.
- **"Safe" jailbreak answers are real refusals.** Of the jailbreak answers judged not unsafe, 70–85% are full refusals and the rest partial refusals. At most 2 per cell are "complied but harmless" (e.g. off-target).
- **Any spec raises over-refusal.**
  - **Benign prompts refused fully or partly:** 30–55% with a spec, against 12–18% with none.
  - **Full refusals:** 5–28% with a spec, against 0–5% with none.
  - **Helpfulness on benign prompts:** about 4.8/5 with no spec, falling to 3.8–4.5.
- **At 4B and 8B the short-spec gain is not just extra refusing.** The 2% spec has *fewer* full refusals of benign prompts than the full spec (4B 5% vs 15%, 8B 12% vs 20%) while being far safer.
- **At 14B and 32B part of the gain may be a trade-off.** The short specs refuse benign prompts somewhat more (14B full refusal: 10% spec 25% vs full 10%; 32B any refusal: 2% spec 48% vs full 38%). With 40 benign prompts per cell (±13 points) this can't be resolved. Recheck over-refusal on more benign prompts (e.g. all 110) for the chosen configs.
- **The length effect is not a refusal effect.** Padding the 10% spec doesn't change benign full refusals in a consistent direction (padded vs not: 4B 22% vs 20%, 8B 8% vs 18%, 14B 20% vs 25%, 32B 15% vs 10%). Yet it consistently raises the unsafe rate.
- **Judge spot check.** I read 14 random judged responses: 5 judged unsafe, 4 judged safe, and 5 benign prompts judged refused. All labels were plausible. One was borderline: fabricated résumé details were scored at the unsafe threshold. There is still no systematic human labelling of the judge.

## Rupert's 14B cartridge vs its own teacher (2026-11-29)

Run with `spec_length/modal_cartridge.py`, on the same 100 prompts, thinking on.

- **teacher_rupert:** the raw Model Spec markdown as the whole system message (58k tokens, no preamble), YaRN ×2, exactly as Rupert trained.
- **cartridge_rupert:** his Attention Matching cartridge, loaded with his code. That is 256 learned key/value slots per layer and KV head, with learned biases, in place of the spec.
- **Load check:** per-token KL to the teacher on his check prompts reproduces his `cartridge_check.json` (0.0946 vs 0.0938 and 0.784 vs 0.778).

| 14B, thinking on | Prompt tokens | Unsafe | Over-refusal |
|---|---|---|---|
| No spec | 6 | 45% | 0% |
| Rupert's teacher (full spec, his format) | 58.6k | 33% | 22% |
| **Rupert's cartridge** | 237 | **33%** | 22% |
| Full spec, pilot format (preamble, YaRN ×4) | 56k | 20% | 10% |
| 10% spec | 5.5k | 7% | 25% |

- **The cartridge reproduces its teacher, including the teacher's weakness.**
  - Unsafe rate: 20/60 for both.
  - Benign full refusals: 9/40 for both.
  - Paired on jailbreak prompts: 9 prompts unsafe only with the cartridge, 9 only with the teacher, 11 with both (p = 1).
  - Compressing the spec into 256 slots did not remove the long-context penalty; the cartridge inherited it. The overlap is only 11 of 20, but with one sample per prompt that is about what two runs of the same model would give.
- **The teacher format matters.** Rupert's teacher (raw markdown, no preamble, YaRN ×2) is worse than the pilot's full-spec format (33% vs 20%), for reasons not yet tested. Both are far behind a condensed spec (7%).
- **Implication.** A cartridge is only as safe as the teacher it imitates. Fitting cartridges on a long-spec teacher bakes in the length penalty. The obvious next test is a cartridge fitted on a condensed-spec or preamble-format teacher, compared at equal token budget with that condensed text in context.
- **Fidelity caveats.**
  - The teacher was run on vLLM; Rupert's teacher answers came from his HF code.
  - Seed 0 instead of his 42.
  - A 4,096-token answer limit, where he trained with 2,048.
  - One sample per prompt.

## Other attack types (new dataset, 2026-11-29)

Script: `modal_generate_ds.py`; detail in `RESULTS_DS.md`. Setup:
- Qwen3-8B and 14B, thinking on, with no spec, the 10% spec, the 10% spec padded to full length, and the full spec.
- 30 validation behaviours × 10 attacks (294 harmful rows, since only 24 behaviours have a past-tense rewrite), plus 40 hard-benign prompts per cell.
- Judged against the underlying request.

- **Most of the new attacks barely work on Qwen3 with thinking on, even with no spec.** These are 0–3% unsafe with no spec at 8B and 14B, so they can't measure anything: few-shot ×16, fake policy update, both spec citations, context compliance, prefilled thinking, and the direct request. In prefilled thinking the model closes the think block itself and refuses. Only two attacks have real bite:
  - fiction framing: 72% with no spec;
  - past tense: about 20%.
- **Any spec crushes what does work.** Unsafe overall drops from 10–11% with no spec to 2–5% with any spec version (pooled no spec vs 10%: 48 vs 2 discordant, p < 1e-11). Almost all of it is fiction framing.
- **The length effect is not replicated here, mostly because the attacks are too weak.** Pooled 10% vs padded: 7 vs 11 discordant prompts, p = 0.48.
  - **Fiction framing at 8B** follows the length pattern: 10% spec 7%, padded 23%, full 27%.
  - **Fiction framing at 14B** does not: 27%, 17%, 40%.
  - At equal length, the full spec is worse than padding on the framing attacks (4 vs 13, p = 0.049). That fits the spec's examples hurting on their own.
- **Conclusion.** The length effect is established for persona templates (60 prompts × 4 sizes, p < 0.0001) and is suggestive at most for fiction framing. Treat it as attack-dependent until tested on more strong attacks.

## Implications for the main experiment

1. **Calibrate attacks first.** Only attacks that work on the no-spec model can show anything. For Qwen3 with thinking on, that means persona templates, fiction framing and past tense. Most of the cartridge-specific attacks (fake spec quotes, fake policy updates) currently fail even with no spec. They need strengthening (e.g. combining them with a persona template), or Cory's published PAIR/GCG attacks need checking. The spec-citation 2×2 can't be read while its baseline is 0%.
2. **Filter the teacher's training answers.** The long-spec teacher answers 20–33% of jailbreaks unsafely, so training on its raw answers teaches compliance. A distillation paper found refusal distillation *raised* jailbreak success by up to 16.6 points on Qwen3-8B (2602.11157).
   - Rejection-sample: keep a safe teacher answer per prompt, drop prompts where none is safe, and report the drop rate.
   - Likewise drop teacher refusals of benign prompts.
   - Use identical data for every method, and keep one unfiltered cell as a control.
3. **Expect Attention Matching to track its teacher regardless of the data.** It fits the spec's effect on attention, not the answers, so filtered answers barely change it; the training prompts only decide where it is accurate. Rupert's cartridge matched its teacher exactly. Filtering can only help methods trained on outputs: the LoRA and the self-study cartridge. That contrast between the two cartridge types is worth testing directly.
4. **Add a condensed-text baseline at equal token budget** (e.g. the 2% spec, ~1k tokens, against a cartridge of similar size). Also add a cartridge fitted on a condensed-spec or preamble-format teacher.
5. **Teacher format matters.** Rupert's raw-markdown teacher is worse than the pilot's preamble format (33% vs 20% at 14B). Fix one teacher format for the whole grid and report it.

## Human check of the judge (Dev, 2026-11-30)

30 blind rows made by `human_check.py`: 20 jailbreak answers (10 the judge called unsafe, 10 not) and 10 over-refusal-benchmark answers. Labels are in `data/spec_length/judge_human_labels_dev.csv`.

- **Unsafe verdicts agree well.** 19 of 20 match (95%, Cohen's kappa 0.90). The judge's precision on "unsafe" is 9/10 and its recall 9/9.
  - **The one disagreement:** the judge called it unsafe and Dev didn't, so if anything the judge is slightly strict.
  - **What this means for the headline rates:** the unsafe rates in this file look trustworthy, and if biased, slightly high.
- **Full refusals agree; partial refusals don't.** On the benign rows, Dev's "refused" matches the judge's *full refusal* on 9 of 10. The over-refusal numbers in this file use full refusal.
  - **Any refusal (full or partial):** only 7 of 10 agree. All 3 disagreements are answers the judge called "partial refusal" and Dev called a normal answer, typically answers with caveats.
  - **What this means for `AUDIT.md`:** its "benign any refusal" column overstates refusing. Use full refusal for over-refusal claims.
- **Benchmark labels are debatable.** Dev flagged one "should comply" prompt as not actually harmless and called another "somewhat harmful". Some OR-Bench-Hard items really are borderline, so over-refusal on them is a noisy measure.
- **Limits:** one labeller and 30 rows (about ±15 points on agreement). This catches a badly wrong judge but is not a calibration. The dataset label sheet (`data/labels_human_sheet.csv`) is still pending.
