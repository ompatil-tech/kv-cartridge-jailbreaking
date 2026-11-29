# Changelog

Shared log for teammates and their agents. Read this before changing anything, and add an entry when you make a change. Newest entries go first.

## Current Status

## Log
- **2026-11-27:** Added `results/gemini-in-context-pilot/`: the Gemini app policy guidelines in context on the initial OpenAI spec pilot setup (Qwen3-8B, the pilot's validation prompts, one answer per prompt, gpt-5-mini judge). Jailbreak unsafe rate 15% / 12% (thinking off / on), against 29% / 23% for the pilot preamble alone and 26% / 24% for the OpenAI spec without examples, with no added over-refusal. With thinking on, the OpenAI spec couldn't be told apart from the preamble alone. Includes the report, the extra checks and the patch to the pilot repo; no prompt text or answer files.
- **2026-11-26:** Added `scripts/build_dataset.py` + `configs/dataset.json`. Builds `data/jailbreak_eval.jsonl` (gitignored) from published sources only: JBB-Behaviors, StrongREJECT, JailbreakBench attack artifacts (PAIR, prompt+random search, JBC/AIM, GCG, DSN), plus direct-request and prefill controls and JBB benign twins. 263 behaviours, 1,294 rows. Severity is null pending the two-labeller pass (`data/severity_labeling.csv`); PAIR rows need a mechanism label. Gaps: no rule-violation items, medical is thin (9), StrongREJECT behaviours only have direct-request rows. Target model: Qwen3-8B.
- **2026-11-24:** Populated `JAILBREAK.md` from Shelly's research handoff: literature findings, proposed dataset design (not yet accepted by Cory), attacks, hypotheses, and how far to trust the numbers. No prompt text included.

## Rules for working in this repo
- **Committing and pushing are fine.** Agents may commit and push. Pull first, and keep `.env` and API keys out of git.

## Design decisions
- **Question:** does learning a KV Cartridge for a safety specification rather than using in-context learning leave a model more susceptible to jailbreak attacks?
- **Target Model:** Qwen3-8B
