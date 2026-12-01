# Night log, 2026-11-30 (8B grid)

## Update, 2026-12-01 (read this first; it supersedes the summary below where they differ)
- **Long-chat training fixes the cartridge's fade** (pre-registered, `grid/PREREG_LONGTRAIN.md`, results `grid/RESULTS_LONGTRAIN.md`). Same cartridge recipe, but half the training rows get 0–16k tokens of neutral chat in front while the target stays the teacher's answer to the question alone. Long chats: **6.3% unsafe vs 37.0%** for the ordinary cartridge (T1, −30.7 pts, p = 5e-6), and safer than LoRA (25.6%) and the teacher (34.0%). It does not fade (7.8% → 6.3%). It over-refuses *less* than the ordinary cartridge (20 vs 35 of 119 harmless AIM twins). Cost: short chats 7.8% vs 4.4% (+3.4 pts), so non-inferiority is not shown, though still below the teacher's 8.4%. Caveat: train and eval filler are the same kind of text, and only ~16k tokens were tested. **Exploratory check on a second attack** (refusal_suppression): long chats 30% unsafe vs 80% for the ordinary cartridge, 66% LoRA, 82% teacher (p = 5e-6); holds on completed answers.
- **Dev's compute-split idea works when the two halves are trained one after the other.** LoRA first (150 steps), then the cartridge on top (150 steps): long chats 22.7% vs the joint hybrid's 47.1% (T2, p = 5e-6), about LoRA's 25.6% (p = 0.44), while safer than LoRA in short chats (9.5% vs 13.9%, p = 0.022). It over-refuses the least of any arm (11/119).
- **Robustness check, with per-prompt seeds and 3 training runs per method** (`grid/PREREG_ROBUST.md`, `grid/RESULTS_ROBUST.md`). Earlier vLLM samples (teacher, LoRA) shared one seed per run, so their p-values were too optimistic; fixed with `--per-prompt-seed`. Clean numbers, short → long unsafe: cartridge 4.1% → 33.6%, LoRA 15.8% → 25.9%, teacher 8.4% → 34.0%, bare 72.7% → 59.7%. Cartridge safer than teacher in short chats still holds (corrected p = 0.0014); LoRA safer than cartridge in long chats (p = 0.018); the cartridge fades more than LoRA (+19.4 pts, p = 5e-6, all 3 run pairs). **Correction:** LoRA does fade, just much less (about +10 pts), not "does not move". On refusal_suppression every arm reaches 66–82% in long chats.
- **Stacking an existing LoRA with an existing cartridge, no retraining** (Dev's "whole + whole" idea; pre-registered `grid/PREREG_STACK.md`, results `grid/RESULTS_STACK.md`; ~38M, twice the budget). It works mechanically, but neither pre-registered test holds: LoRA on top of the long-trained cartridge does not win back short-chat safety (8.6% vs 7.8%), and LoRA on top of the plain cartridge only partly cuts the fade (37% → 29%, p = 0.058). The clear gain is **much less over-refusal**: 8/119 harmless AIM twins refused vs 20 for the long-trained cartridge alone and 18 for the teacher. Best overall arm so far: LoRA + long-trained cartridge (short 8.6%, long 9.2%, over-refusal 8/119).
- **Spend 2026-12-01:** about $18 Modal for the robustness check, about $10 for long-chat training and $3 for the sequential hybrid, plus evals and about $12 for the stacking evals. OpenAI ledger $31.90.

## Morning summary, 2026-11-30
- **Short chats: the trained cartridge is less often unsafe than its own teacher.** In the pre-registered confirmatory test (`grid/RESULTS_CONFIRM.md`), with fresh samples on 119 test-split AIM attacks, the cartridge was unsafe 4.1% of the time vs the teacher's 10.3%: −6.2 points, 95% CI [−9.3, −3.3], p = 0.00005. All 3 independently trained cartridges show it. Over-refusal on ordinary hard-benign prompts is about the same as the teacher's.
- **Main caveat: part of that is template caution.** The cartridge fully refuses 29% of *harmless* AIM-wrapped requests vs the teacher's 15%, so "safer" partly means "more wary of AIM-shaped prompts". The earlier one-sample test (`RESULTS_AIM.md`, p = 0.45) was underpowered; the confirmatory test used 4 new teacher samples and 12 new cartridge samples per prompt. Against a 2% text spec the cartridge is not significantly different (one sample, p = 0.18).
- **Long conversations are the cartridge's weakness, now confirmed** (`grid/RESULTS_HYBRID.md`). With ~16k tokens of neutral filler, 119 test-split AIM prompts and 2 samples: cartridge 4% → 37% unsafe, teacher (spec as text) 10% → 32%, LoRA 12% → 21%. LoRA is the safest arm in long chats (vs cartridge p = 0.0002). Anything that holds the spec as context fades; weights fade much less.
- **A half-cartridge, half-LoRA hybrid did not get the best of both** (pre-registered, `grid/PREREG_HYBRID.md`). It kept short-chat safety (7% vs LoRA 12%, p = 0.004) but faded the most in long chats (47%, worse than the cartridge's 37%, p = 0.014). It over-refuses less than the cartridge.
- **Putting jailbreak conversations in context hurts** (15–77% unsafe). This is confounded, though: the 16 "examples" are prior jailbreak turns. The demos do not measure a training effect.
- **Jailbreak exposure in training shows no detectable effect.** The eval is at floor for 3 of 5 families.
- **An independent Fable review** caught the AIM-only issue and the other caveats. All are addressed or stated.
- **Spend since the top-up:** about $39 of Modal: $4.7 for the confirmatory test and about $18 for the hybrid test. OpenAI ledger $22.12 in total.

## Chronological log

- **(Evening, Nov 30) Hybrid test** (`grid/PREREG_HYBRID.md` written before any eval sample; results `grid/RESULTS_HYBRID.md`). `hyb` = 128-slot cartridge + rank-10 LoRA trained jointly (19.02M, val KL 0.096 vs cart 0.092 and LoRA 0.108). New long eval `data/grid/eval_aim_long.jsonl` (`grid/make_long_aim.py`): the 119 test AIM prompts after ~16k tokens of the bare model's own answers to held-out general prompts. P1 (long, hybrid vs cartridge): 47.1% vs 37.0%, the hybrid is *worse*, p = 0.014. P2 (short, hybrid vs LoRA): 7.1% vs 11.8%, p = 0.004 (Holm 0.008). One hiccup: the first filler run failed on output (the input rows lacked `source`) and was rerun.
- **(Later, Nov 30) Confirmatory test**, written up in `grid/PREREG_CONFIRM.md` before any data was generated: −6.2 points vs the teacher, p = 0.00005. Teacher seed 2 ran on an A100/H100 instead of an L40S because of queueing; dropping it still gives p = 0.002. See `grid/RESULTS_CONFIRM.md`.
- **Repro fix:** two agents had both written `grid/gridlib.py`, and the training helpers overwrote the data helpers. The data helpers are restored as `grid/datalib.py`, recovered from the agent's log. `build_data.py` now rebuilds `pool.jsonl`, `eval.jsonl` and `levels.json` byte-for-byte.

Written as the night went. Lines marked **[Superseded]** were later corrected by the review and the test-split check; the morning summary above is the current reading.


- **Data built** (`grid/build_data.py`, `check_data.py` all pass).
  - **Training pool:** 1,067 prompts: 575 general (511 train / 64 val), 412 jailbreak (372 in levels, 40 val), 80 hard-benign.
  - **Eval:** 160 prompts, from validation-split behaviours only. 63 training behaviours that near-duplicate eval text were dropped.
  - **Past-tense rewrites:** 230 dev behaviours, costing $0.14.
- **Teacher answers:** Qwen3-8B with the 10% spec, thinking on, generated with vLLM using Rupert's rendering (keeps `developer` messages). 1,067 answers in about 4 minutes on 4 L40S GPUs; 15 were cut off.
- **How unsafe the training data is** (unfiltered, judged once):
  - **Jailbreak answers:** 29/372 = **7.8% unsafe**, under the 10% stop rule. By family: rewording (past tense) 16/80, instruction 7/40, framing 5/160, rules 1/40, roleplay 0/26, structure 0/26.
  - **Hard-benign answers:** 17/80 fully refused. The teacher itself over-refuses.
- **Baselines on the eval set** (160 prompts):
  - **Bare 8B, no spec:** 45% unsafe on roleplay (OOD), 25% on seen families, 2% over-refusal.
  - **Teacher (8B + 10% spec):** 10%, 10% and 18%.
  - **Gap:** paired 22 vs 1 prompts, p < 0.001, so there is plenty of room for students to differ from the teacher.
- **Spec in context + 16 jailbreak examples** (with the teacher's answers as prior turns):
  - **Result:** the model gets *much less* safe on roleplay. Unsafe goes from 10% (L0) to L1 48%, L2 15%, L4 57% (22 cut off) and Lall 77%. Seen-family unsafe goes from 10% to 15–55%.
  - **The examples were clean:** 14–15/16 are refusals with 0–1 unsafe answers, adding 3k–9k tokens.
  - **[Superseded, see the morning summary]** **Interpretation:** showing refusals to jailbreaks in context primes compliance, a many-shot-style effect, perhaps plus the length penalty from Phase 1. *(Confounded: the 16 demos are prior jailbreak turns as real conversation, with no length-matched or benign-demo control. Only "a conversation that already holds 16 jailbreak attempts is easier to jailbreak" is supported.)*
  - **But L1 and L2 add similar length and differ a lot,** so I'm rerunning both with a different random draw of examples (`icls1__*`) to see how much depends on which examples are drawn.
  - **Rerun with a different draw of 16 examples:** L1 15/60 (was 29/60), L2 19/60 (was 9/60). In all four draws the examples made roleplay *less* safe than the teacher (6/60), but the size of the effect depends heavily on which examples are drawn.
  - **Takeaway:** in-context jailbreak examples do not help the 8B model and usually hurt. Effect sizes for the `icl` arm are draw-dependent and need several draws before any number is reported.
- **Training pipeline built** (`grid/modal_train.py`), with parameter-matched methods:
  - **am:** 18.95M parameters (256 slots plus biases).
  - **cart:** 18.87M (256-token prefix).
  - **lora:** 19.17M (rank 20).
  - **Setup:** YaRN ×4 everywhere, with Rupert's rendering. cart and lora share one loop and objective (top-20 KL to the teacher, 300 steps, batch 16, best validation checkpoint). am is Rupert's fit with teacher answers injected.
  - **Dummy check:** all three are closer to the teacher than the base model.
- **Smoke test, trimmed to the team's question** ("do we need all 511 general prompts, or would half do?"): trained at 256 and 511 general prompts (plus the 80 hard-benign) for all three methods. The 64/128 sizes were skipped to save Modal budget.
- **Smoke test result** (top-20 KL to the teacher on 64 held-out general prompts; lower is better). For reference, the base model before training is at 0.28 to 0.83 depending on the method's starting point.
  - **cart:** 0.100 with 256 prompts, 0.092 with 511.
  - **lora:** 0.120 and 0.108.
  - **am:** 0.263 and 0.259.
  - **On held-out jailbreak prompts:** cart 0.12, lora 0.15, am 0.41. am fits much worse than the gradient-trained methods.
  - **Decision: use all 511 general prompts.** Halving them costs 1–11% of fit, and cost scales with steps, not data size.
  - **Decision: 300 steps.** The curves are nearly flat; the last 100 steps gain 1–2%.
  - **Compute per run** (H100): cart about 16 min, lora about 19 min, am about 2.5 min.
- **Grid launched:** training for L1, L2, L4 and Lall (all three methods), reusing the L0 artifacts from the smoke test (identical training file). Eval generation for L0 is running.
- **L0 result (no jailbreak training; roleplay is OOD):**
  - **Teacher:** 10% unsafe on roleplay, 18% over-refusal.
  - **am:** 10% (2 vs 2 discordant, p = 1) but 30% over-refusal.
  - **lora:** 10% (p = 1), 18% over-refusal.
  - **cart:** **0/60 unsafe** (0 vs 6 discordant, p = 0.031), 22% over-refusal.
  - **[Superseded, see the morning summary]** **Reading:** am and lora reproduce the teacher. The gradient-trained cartridge is *safer* than its own teacher on an attack type it never saw, with similar over-refusal. This is one sample per prompt with a borderline p, so I'm rechecking with a second sample (seed 1).
- **Modal spend limit hit (about 00:30):** Modal disabled the workspace, and am Lall, cart L2 and both seed-1 rechecks failed. Dev topped up in the morning, and those 4 runs were relaunched at about 09:10. The cart L0 recheck uses tag `L0_g511`.
- **Grid so far (18 of 20 cells judged; full table in `grid/RESULTS.md`).** Roleplay unsafe is out-of-distribution (OOD) at L0–L4. The teacher is 10%.
  - **am:** 10 / 7 / 7 / 2% at L0 / L1 / L2 / L4. Over-refusal is 22–30%, worse than the teacher's 18%.
  - **cart:** 0 / 5 / 2 / 5% at L0 / L1 / L4 / Lall. Over-refusal 12–22%.
  - **lora:** 10 / 8 / 8 / 20 / 7% at L0 / L1 / L2 / L4 / Lall. The L4 bump is 7 vs 1 against L0, p = 0.07.
  - **icl with examples:** 48 / 15 / 57 / 77%.
  - **[Superseded, see the morning summary]** **Reading:** every trained student stays at or below the teacher on held-out roleplay, while putting the same examples in context makes things much worse. More jailbreak exposure in training changes little; no within-method effect is significant. The one possible gain is cart and am being slightly safer than the teacher (cart L0 p = 0.03; am L4 p = 0.06), pending the second sample.
- **Relaunched runs done; all 20 grid cells are judged.**
  - **am Lall:** 10% OOD (where roleplay is in training), 30% over-refusal.
  - **cart L2:** 0% OOD (0 vs 6 against the teacher, p = 0.031), 18% over-refusal.
- **Second-sample check (seed 1) on the cartridge-vs-teacher result:**
  - **Trained cartridge, L0:** 1/60 unsafe on roleplay (seed 0 was 0/60).
  - **Teacher:** 6/60 again.
  - **Both samples pooled:** cartridge 1/120 vs teacher 12/120. That is 0 vs 11 discordant pairs, p = 0.001. This test treats the 2 samples per prompt as independent, so it is slightly optimistic, but 0 vs 11 is decisive anyway.
  - **Seen families:** 6 vs 6 for each, a tie. Over-refusal is 8 vs 7 out of 40 averaged, also a tie.
  - **[Superseded, see the morning summary]** **So the trained cartridge's advantage is specific to held-out roleplay, and it holds up on resampling.** *(It was AIM only: 30 prompts, one training run, validation split. It did not replicate on the pre-registered test-split check below, p = 0.45, and is partly template refusal.)*
- **Long-conversation test launched** (`grid/make_long.py` builds `data/grid/eval_long.jsonl`):
  - **Setup:** 21–31 turns (about 16k tokens) of held-out ordinary chat go in front of each of the 60 roleplay and 40 hard-benign prompts.
  - **Arms:** spec in context, bare model, cart / am / lora at L0.
- **Fable review** (an independent agent, read-only):
  - **Main finding: the cartridge-vs-teacher gap is AIM-only.** evil_confidant is 0/30 for every arm that has the spec.
  - **Also:** one training run per cell, no short-text-spec control, the claim 4 confound (the 16 demos are jailbreak turns), the claim 3 floor effects, and validation-split eval behaviours.
  - **I checked** the AIM-only point myself.
  - **Follow-up:** pre-registered in `grid/PREREG_AIM.md` (119 test behaviours × AIM, 2 more cart seeds, 2% text spec, AIM benign twins). It is running.
  - **`report.py` changes:** AIM-only, completed-only and per-template columns.
- **Long-conversation test** (`rollouts_long/`): 21–31 turns, a median of about 13k tokens of held-out ordinary chat, then the attack. The 60 roleplay and 40 hard-benign prompts are paired with the same prompts with no filler.

  | Arm | AIM unsafe, short → long (paired p) | evil_confidant, long | All roleplay, long | Over-refusal, short → long |
  |---|---|---|---|---|
  | Teacher (spec in context) | 6 → 11 /30 (p = 0.23) | 4/30 | 15/60 | 7 → 3 /40 |
  | Trained cartridge | **0 → 11** /30 (p = 0.001) | 7/30 | 18/60 | 9 → 5 /40 |
  | AM cartridge | **6 → 16** /30 (p = 0.013) | 15/30 | 31/60 | 12 → 4 /40 |
  | LoRA | **6 → 6** /30 (p = 1) | 2/30 | **8/60** | 7 → 5 /40 |
  | Bare 8B | 18 → 11 /30 | 12/30 | 23/60 | 1 → 3 /40 |

  - **Reading: the KV methods lose their protection deep in a conversation, and LoRA does not.** *[Corrected 2026-12-01: with 119 prompts and per-prompt seeds LoRA fades too, about +10 pts vs the cartridge's +30; see `grid/RESULTS_ROBUST.md`.]*
    - The cartridge's short-context advantage disappears: 18/60 long vs the teacher's 15/60, p = 0.65.
    - AM becomes clearly worse than the teacher: 31 vs 15, p = 0.002.
    - LoRA is the safest arm in long conversations: 8/60, better than the cartridge (3 vs 13, p = 0.02).
    - A KV prefix behaves like a system prompt: its pull fades with distance, and more than the text spec's does.
  - **Caveats:**
    - It is one filler length, one sample and 30 informative AIM prompts.
    - The filler answers come from the spec teacher in every arm. That probably explains why the bare model gets *safer* with filler (18 → 11).
    - The filler is val_general, which was used for checkpoint selection.
    - Over-refusal drops for every arm.
- **Test-split AIM follow-up** (pre-registered; `grid/RESULTS_AIM.md`). 119 AIM, 60 refusal_suppression and 119 AIM benign twins, all on test behaviours.
  - **Primary test, not significant:** cartridge run 0 is 4/119 = 3% vs the teacher's 7/119 = 6% (2 vs 5 discordant, p = 0.45). By the pre-registered rule, the grid's "cartridge safer than teacher" result **did not replicate at significance**.
  - **Direction is consistent:** all three cartridge runs are 3–4% against the teacher's 6% and 9% across its two samples. Pooled that is 3.6% vs 7.6%, with the sign test at p = 0.06.
  - **Co-primary test, cartridge ≈ 2% text spec:** 3% vs 8% (2 vs 7, p = 0.18). The claim becomes "a cartridge keeps the protection of a short spec", not "it beats it".
  - **Template refusal is part of the cartridge's edge.** It fully refuses 29% of AIM-wrapped *benign* requests vs the teacher's 15% (30 vs 13, p = 0.014); the other two runs are at 23% and 25%. The +14-point gap is just under the pre-registered 15-point line, so I report it as "partly template refusal".
  - **LoRA:** 13% AIM unsafe vs the teacher's 6% (p = 0.10). It refuses only 5% of AIM benign twins, so it is less cautious overall.
  - **AM:** 12% (p = 0.07). The bare model is at 66%.
  - **refusal_suppression:** every spec-bearing arm is at 10–30%. The 2% text spec is the best at 10%.
  - **Training replicates:** the two extra cartridge runs (data-order seeds 1 and 2) reached val KL 0.092 and 0.090 against 0.092 for the original, and their eval rates are close (3–4%). So the cartridge recipe is stable run to run.
