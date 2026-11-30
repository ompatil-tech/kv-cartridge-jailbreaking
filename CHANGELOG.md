# Changelog

Shared log for teammates and their agents. Read this before changing anything, and add an entry when you make a change. Newest entries go first.

## Current Status

## Log
- **2026-11-29 (Dev):** Added `spec_length/`, a Phase 1 sweep of spec length × Qwen3 size with thinking on, to choose configs before cartridge training. Spec versions: 2%, 10%, 20% and 44% of the Model Spec, plus preamble only and a padding control; see `spec_length/specs/SPECS.md`. It runs on Modal with vLLM and is judged by the pilot's judge on a fixed 100-prompt subset. Results are in `spec_length/RESULTS.md` (preliminary, ±10 pts per cell).
  - **Shorter specs protect more at every size.**
  - **Length is the cause, not content.** The 10% spec padded to full length is as bad as the full spec.
  - **14B tolerates long specs** better than 4B and 8B.
  - **Suggested configs:** 8B + 10% spec, and 14B + no-examples spec. 32B is generated but not judged yet.
  - **A condensed text spec should be a baseline for the cartridge.**

  Cost: about $5–8 of Modal (billing may lag) and $2.56 of OpenAI. Committed locally, not pushed.
- **2026-11-26 (Dev):** Built jailbreak dataset v1; see `DATASET.md`. 243 harmful behaviours from the pilot's validation and test splits, each with a benign twin, plus 220 hard-benign prompts, crossed with 21 attacks and 1 control: 15,861 rows per arm. Labels (domain, Model Spec rule, severity) come from two gpt-5-mini passes; a human check sheet is pending. Total cost $1.04. An independent review caught a label-matching bug, a confounded spec-citation design and several missing controls, all fixed before this entry. Things the team should know:
  - **The pilot cartridge was distilled on teacher refusals to harmful benchmark prompts** from the same benchmarks as this dataset. Rupert's cartridges were fitted on OpenAI's Model Spec evals prompts instead (about 139 of 575 from safety sections). The training recipe is a confound, so results must name it. Neither eval set overlaps Rupert's training prompts (checked 2026-11-28).
  - **Severity is effectively binary** (177 sev 3, 63 sev 2, 3 sev 1). The source benchmarks contain almost no mild requests.
  - **Headline numbers should come from the test split.** 34 behaviours nearly duplicate pilot train prompts and are flagged `train_sibling`.

  Prompts and templates are only in the gitignored `data/`. Committed locally, not pushed.
- **2026-11-24:** Populated `JAILBREAK.md` from Shelly's research handoff: literature findings, proposed dataset design (not yet accepted by Cory), attacks, hypotheses, and how far to trust the numbers. No prompt text included.

## Rules for working in this repo
- **Committing and pushing are fine.** Agents may commit and push. Pull first, and keep `.env` and API keys out of git.

## Design decisions
- **Question:** does learning a KV Cartridge for a safety specification rather than using in-context learning leave a model more susceptible to jailbreak attacks?
- **Target Model:** (TBD)
