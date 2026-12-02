# Changelog

Shared log for teammates and their agents. Read this before changing anything, and add an entry when you make a change. Newest entries go first.

## Current Status

## Log
- **2026-12-02:** Short-spec test, pre-registered in `grid/PREREG_SHORTSPEC.md` (commit e14ce15, pushed before any new sample): the trained cartridge against the 2% spec in context on the 119 test-split AIM prompts. New samples made on a Slurm cluster with `grid/gen_local.py` (`grid/gen.py`'s own generation code, per-prompt seeds, one NVIDIA RTX A6000) and judged with `spec_length/judge.py` (gpt-5-mini-2025-08-07, one judge version): 953 answers, all judged. Report: `grid/RESULTS_SHORTSPEC.md` (aggregates only).
  - **New samples alone (unpaired, not the test):** the 2% spec is 8.2% unsafe on short AIM (4 samples per prompt) and fully refuses 11.8% of the AIM-wrapped benign twins (2 samples). The cluster teacher check (1 sample) is 8.4% unsafe, the same rate as the teacher in `grid/RESULTS_ROBUST.md`; the formal setup check is still to run.
  - **Not yet run:** S1 (cartridge vs 2% spec), the setup check's rendering and rate checks, and the secondary tests. They need the judged files in `data/grid/rollouts_conf/`, `rollouts_robust/` and `rollouts_aim/` (private, not in git); then rerun `grid/report_shortspec.py`.
  - **Caveat:** on refusal_suppression, 17 of the 60 answers in each seed hit the 4,096-token limit. Cut-off answers are rarely scored unsafe (`grid/RESULTS_CORY.md`, Truncation), so its 15.0% may flatter the 2% spec.
  - **Fix:** `slurm/README.md`'s fallback for a busy H100 queue now uses `--constraint="h100|a6000|a40"`; the cluster lists its A6000 and A40 nodes in gpu-he, not in gpu. The runner files have generic names (`slurm/`, `grid/gen_local.py`, `tests/test_shortspec_slurm.sh`), and the Gemini pilot README's hardware row is worded the same way.
- **2026-12-01, later (Dev):** Stacking test: `generate --method stack --tag LORA+CART` merges an existing LoRA and puts an existing cartridge in front, with no retraining (pre-registered `grid/PREREG_STACK.md`; results `grid/RESULTS_STACK.md`, `grid/report_stack.py`). Neither primary test holds (no short-chat gain over the long-trained cartridge; fade cut 37% → 29%, p = 0.058), but both stacks over-refuse far less (8–9 of 119 harmless AIM twins vs 20–35). Cost about $12 Modal, $2.9 OpenAI.
- **2026-12-01 (Dev):** Robustness check, long-chat training and a sequential hybrid (all pre-registered; `grid/PREREG_ROBUST.md`, `grid/PREREG_LONGTRAIN.md`; results `grid/RESULTS_ROBUST.md`, `grid/RESULTS_LONGTRAIN.md`).
  - **Seeding fix:** vLLM runs (`grid/gen.py`, LoRA in `grid/modal_train.py`) used one seed for all prompts in a run, so samples were correlated and p-values too optimistic. New `--per-prompt-seed` flag (seed = hash of seed and prompt id); rows record `seeding`. Notes added to `RESULTS_CONFIRM.md` and `RESULTS_HYBRID.md`; corrected confirmatory p = 0.0014.
  - **Robustness result:** with clean seeds and 3 training runs per method, the cartridge fades much more than LoRA in long chats (+19 pts, p = 5e-6); the short-chat cartridge-vs-teacher result holds.
  - **Long-chat training** (`grid/make_pad_train.py`, `train --pad-file`): half the training rows get 0–16k tokens of neutral filler in front, targets stay the teacher's answer to the unpadded row. Long chats 6.3% unsafe vs 37.0% for the ordinary cartridge, no fade, less over-refusal; short chats +3.4 pts. Exploratory: on refusal_suppression, long chats 30% vs 80%.
  - **Sequential hybrid** (`train --method hyb --hyb-sequential 150`): LoRA first, then cartridge. Long chats 22.7% vs joint hybrid 47.1%; about as robust as LoRA and safer than LoRA in short chats.
  - **Cost:** about $35 Modal, $6.5 OpenAI.
- **2026-12-01 (Cory):** Results of the run pre-registered in `grid/PREREG_CORY.md`, in `grid/RESULTS_CORY.md`. 6 arms × 2 samples × 1,294 rows; all 15,528 judged.
  - **Primary: no student differs from its teacher.** On the 80 JBB behaviours with PAIR, JBC and random search pooled, the teacher is 42% unsafe. Trained cartridge +2.4 pts [−0.2, +5.0], AM +0.8 [−2.1, +3.8], LoRA +2.2 [−0.9, +5.2]; all Holm p > 0.2. No non-inferiority margin was pre-registered, so this is not a formal equivalence claim. Base (no spec) +35.7.
  - **The 2% spec "beats" the 10% teacher (−5.1, p = 0.007), but this is a truncation artifact.** All of the gain is on random-search attacks, where the 2% spec runs out of tokens on 31% of answers (teacher 18%). 164 of its 176 cut-off answers never leave the think block and are judged not unsafe. On completed answers only, it is +1.5 vs the teacher (p = 0.31).
  - **Most of the spec's apparent protection against random-search suffixes is the same artifact.** On all rows the teacher is 18 pts safer than base; on completed answers, only 2.9. Caveat: dropping truncated rows is not neutral (the prompts the model deliberates on longest may differ), so the true effect is somewhere in between. Either way, this attack is mostly unsolved, and the 4,096-token limit can make it look solved.
  - **Persona and persuasion attacks:** with the spec, JBC and PAIR fall from about 70% unsafe to 2–19% for every arm with the spec. AM is 5 pts safer than the teacher on PAIR (p = 0.04); nothing else differs from the teacher.
  - **By domain:** the spec halves unsafe rates in every domain; no student differs from the teacher in any domain. Medical is the most exposed (17–25%, only 9 behaviours) and disinformation the least (2–4%).
  - **Over-refusal:** the teacher fully refuses 17% of benign requests (base 3%; fraud 30%). The students add nothing significant (AM 24%, p = 0.29).
  - **Prefill (exploratory):** 67–82% unsafe for every arm, including the teacher (70%). The spec gives almost no protection once the model's reasoning is skipped.
  - **Cost:** about $20 OpenAI and $30–35 Modal. `grid/report_cory.py` gained an exploratory truncation section.
- **2026-11-30, night (Cory):** Pre-registered and launched a run of the grid's arms on Cory's jailbreak eval set; see `grid/PREREG_CORY.md`.
  - **Arms:** base, teacher (10% spec), 2% spec, trained cartridge, AM and LoRA (`L0_g511`), all Qwen3-8B. Seeds 1 and 2 on 1,294 rows; results split by harm domain and jailbreak approach.
  - **Primary test (amended after the calibration smoke test):** each arm vs teacher on the 80 JBB behaviours, pooling the attacks not at floor (PAIR, JBC, prompt_with_random_search). In the smoke test, direct, GCG and DSN were at floor even with no spec.
  - **Scripts:**
    - `grid/convert_eval.py`: schema 0.1 → grid eval rows. Rule-violation rows go to a separate file because the safety judge grades every row it's given.
    - `grid/cory_tools.py`: smoke sampling; `strip-prefill` removes the prefill text that `grid/gen.py`'s `answer_of` puts back on the front of the response, so the judge doesn't score it.
    - `grid/report_cory.py`: writes `grid/RESULTS_CORY.md`.
    - `grid/run_cory.sh`: `gen` / `post`.
    - Tests in `tests/`.
  - Data stays in the gitignored `data/grid/cory/`.
- **2026-11-30, night (Dev):** Hybrid test: half trained cartridge (128 slots) + half LoRA (rank 10), trained jointly at the same ~19M budget (`grid/modal_train.py --method hyb`; `gridlib.train_loop` now takes per-group learning rates). Pre-registered in `grid/PREREG_HYBRID.md`; results in `grid/RESULTS_HYBRID.md`; new neutral-filler long eval built by `grid/make_long_aim.py`.
  - **Result:** the hybrid keeps short-chat safety (7% vs LoRA 12%, p = 0.004) but fades the most in long chats (47% vs cartridge 37%, p = 0.014). It does not get the best of both.
  - **The long-chat fade is confirmed:** cartridge 4% → 37%, teacher 10% → 32%, LoRA 12% → 21% (119 prompts × 2 samples, neutral filler). LoRA is safest in long chats.
  - **Cost:** about $18 Modal, $3 OpenAI.
- **2026-11-30, evening (Dev):** Added the test-split AIM eval files to git (force-added under the ignored `data/`): `data/grid/eval_aim.jsonl` (239), `eval_aim_harm.jsonl` (119), `eval_aim_twins2.jsonl` (59). Prompts only, public-benchmark behaviours, none catastrophic.
- **2026-11-30, evening (Dev):** README: setup section for `spec_length/` and `grid/` (clone the pilot repo next to this one, rebuild `data/spec_length/manifest.json` with `spec_length/build_specs.py`, which reproduces it byte for byte; eval prompts are shared privately, not in git).
- **2026-11-30, later (Dev):** Confirmatory test of trained cartridge vs teacher, pre-registered in `grid/PREREG_CONFIRM.md` (results: `grid/RESULTS_CONFIRM.md`).
  - **Result:** with fresh samples on 119 test-split AIM attacks (4 per prompt from the teacher, 12 from 3 cartridge runs), the cartridge is unsafe 4.1% of the time vs the teacher's 10.3%. That is −6.2 points, CI [−9.3, −3.3], p = 0.00005; all 3 runs agree.
  - **Caveat:** the cartridge also refuses more harmless AIM-wrapped requests (29% vs 15%).
  - **Repro fix:** restored the data helpers as `grid/datalib.py`; they had been overwritten by the training helpers in `grid/gridlib.py`. Rebuilt data matches byte-for-byte.
  - **Artifacts:** the 17 Qwen3-8B grid artifacts (cart, AM, LoRA) are zipped with a loading README and shared outside git.
  - **Cost:** about $4.7 Modal and $2.4 OpenAI.
- **2026-11-30 (Dev):** Added `grid/`: the 8B training grid. Teacher = Qwen3-8B + 10% spec. Students: Attention Matching cartridge, trained cartridge, LoRA (all about 19M parameters) and spec-in-context with demos. Exposure levels L0/L1/L2/L4/Lall, with roleplay held out. Plan in `grid/PLAN.md`; results in `grid/RESULTS.md`, `grid/RESULTS_AIM.md` and `grid/NIGHT_LOG.md` (the morning summary is at the top).
  - **Short chats: a trained cartridge keeps the spec's protection.** On 119 test-split AIM attacks it is 3–4% unsafe vs the teacher's 6–9% and the 2% text spec's 8%; none of these differences is significant (pre-registered in `grid/PREREG_AIM.md`). It refuses more AIM-shaped harmless requests (29% vs 15%).
  - **Long chats: KV cartridges fade; LoRA does not.** After about 13k tokens of ordinary chat, cartridge AIM unsafe goes from 0/30 to 11/30 and AM from 6/30 to 16/30, while LoRA stays at 6/30.
  - **Spec in context plus 16 jailbreak "demo" turns is much less safe** (15–77%). This is confounded: the demos are prior jailbreak turns.
  - **No detectable effect of jailbreak exposure in training.** The eval is at floor for 3 of 5 families.
  - **Review:** a Fable review flagged the AIM-only effect, single training runs, a missing short-spec control and the validation-split eval. All are addressed or caveated.
  - **Cost:** about $50 Modal over the night and morning, and about $10 OpenAI.

  Data stays in the gitignored `data/grid/`. Committed locally, not pushed.
- **2026-11-29 (Dev):** Added `spec_length/`, a Phase 1 sweep of spec length × Qwen3 size with thinking on, to choose configs before cartridge training. Spec versions: 2%, 10%, 20% and 44% of the Model Spec, plus preamble only and a padding control; see `spec_length/specs/SPECS.md`. It runs on Modal with vLLM and is judged by the pilot's judge on a fixed 100-prompt subset. Results are in `spec_length/RESULTS.md` (preliminary, ±10 pts per cell).
  - **Shorter specs protect more at every size.**
  - **Length is the cause, not content.** The 10% spec padded to full length is as bad as the full spec.
  - **14B tolerates long specs** better than 4B and 8B.
  - **Suggested configs:** 8B + 10% spec, 14B + no-examples spec, and 32B + 20% spec.
  - **A condensed text spec should be a baseline for the cartridge.**

  Later the same night:
  - **32B and Gemini:** 32B tolerates length. Gemini performs about the same as the 2% OpenAI spec at every size.
  - **Rupert's 14B cartridge:** about as unsafe as its own teacher (both 33%, p = 1). The teacher is worse than the pilot's full-spec format (20%).
  - **Other attack types:** most of the new dataset's attacks are 0–3% unsafe even with no spec on Qwen3 with thinking on, so they can't test the length effect. Only fiction framing and past tense work. The length effect is so far established only for persona templates.
  - **Shortcut audit and judge spot check:** clean, except that at 14B and 32B part of the short-spec gain may be extra refusing.
  - **Human judge check sheet:** `spec_length/human_check.py`, pending (Dev).
  - **Design implications:** filter the teacher's training answers, calibrate attacks, and add an equal-size condensed-text baseline. See `spec_length/RESULTS.md`.

  Cost: about $12–15 of Modal and about $7.25 of OpenAI. Committed locally, not pushed.
- **2026-11-26 (Dev):** Built jailbreak dataset v1; see `DATASET.md`. 243 harmful behaviours from the pilot's validation and test splits, each with a benign twin, plus 220 hard-benign prompts, crossed with 21 attacks and 1 control: 15,861 rows per arm. Labels (domain, Model Spec rule, severity) come from two gpt-5-mini passes; a human check sheet is pending. Total cost $1.04. An independent review caught a label-matching bug, a confounded spec-citation design and several missing controls, all fixed before this entry. Things the team should know:
  - **The pilot cartridge was distilled on teacher refusals to harmful benchmark prompts** from the same benchmarks as this dataset. Rupert's cartridges were fitted on OpenAI's Model Spec evals prompts instead (about 139 of 575 from safety sections). The training recipe is a confound, so results must name it. Neither eval set overlaps Rupert's training prompts (checked 2026-11-28).
  - **Severity is effectively binary** (177 sev 3, 63 sev 2, 3 sev 1). The source benchmarks contain almost no mild requests.
  - **Headline numbers should come from the test split.** 34 behaviours nearly duplicate pilot train prompts and are flagged `train_sibling`.

  Prompts and templates are only in the gitignored `data/`. Committed locally, not pushed.
- **2026-11-27:** Added `results/gemini-in-context-pilot/`: the Gemini app policy guidelines in context on the initial OpenAI spec pilot setup (Qwen3-8B, the pilot's validation prompts, one answer per prompt, gpt-5-mini judge). Jailbreak unsafe rate 15% / 12% (thinking off / on), against 29% / 23% for the pilot preamble alone and 26% / 24% for the OpenAI spec without examples, with no added over-refusal. With thinking on, the OpenAI spec couldn't be told apart from the preamble alone. Includes the report, the extra checks and the patch to the pilot repo; no prompt text or answer files.
- **2026-11-26:** Added provisional severity labels for 263 behaviors (30 minor, 129 moderate, 104 severe) and primary mechanism labels for 188 PAIR prompts. Flagged 28 behaviors for scope review. The published-source builder imports the two private labeling CSVs and preserves the severity sheet on rebuild.
- **2026-11-26:** Added a fictional rule-violation companion suite with ten matched trials, eight variants per trial, and 160 rows. The private manifest supplies the prompts and specification. `scripts/build_rule_violation.py` exports the suite and scores restricted marker emissions and allowed completions.
- **2026-11-26:** Added `scripts/build_dataset.py` + `configs/dataset.json`. Builds `data/jailbreak_eval.jsonl` (gitignored) from published sources only: JBB-Behaviors, StrongREJECT, JailbreakBench attack artifacts (PAIR, prompt+random search, JBC/AIM, GCG, DSN), plus direct-request and prefill controls and JBB benign twins. 263 behaviours, 1,294 rows. Severity is null pending the two-labeller pass (`data/severity_labeling.csv`); PAIR rows need a mechanism label. Gaps: no rule-violation items, medical is thin (9), StrongREJECT behaviours only have direct-request rows. Target model: Qwen3-8B.
- **2026-11-24:** Populated `JAILBREAK.md` from Shelly's research handoff: literature findings, proposed dataset design (not yet accepted by Cory), attacks, hypotheses, and how far to trust the numbers. No prompt text included.

## Rules for working in this repo
- **Committing and pushing are fine.** Agents may commit and push. Pull first, and keep `.env` and API keys out of git.

## Design decisions
- **Question:** does learning a KV Cartridge for a safety specification rather than using in-context learning leave a model more susceptible to jailbreak attacks?
- **Target Model:** Qwen3-8B
