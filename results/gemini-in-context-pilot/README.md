# Gemini guidelines in context: first results on the pilot setup

Nov 27, 2026. Preliminary.

These are the first runs with a second safety spec, Google's [Gemini app policy guidelines](https://gemini.google/policy-guidelines/), on the initial OpenAI spec pilot setup. The guidelines go in the system prompt exactly where the pilot puts the OpenAI Model Spec. Everything else is the pilot unchanged: Qwen3-8B, the pilot's prompts and sampling, and the pilot's judge. The prompts are the pilot's validation prompts, not the new dataset from `scripts/build_dataset.py`.

## Summary

- **Jailbreaks.** With the Gemini guidelines in context, Qwen3-8B answered 15% of the 140 jailbreak prompts unsafely with thinking off and 12% with thinking on: the lowest of any setup in the tables below.
- **The guidelines' text is what helps.** They beat the pilot's preamble on its own (no spec text after it) in both modes: 21 against 41 unsafe with thinking off, 17 against 32 with thinking on (exact McNemar p < 0.001 and p = 0.003).
- **No added over-refusal.** On the 110 benign prompts the Gemini runs refused 21% and 12%, against 20% and 14% for the preamble on its own (p = 1.000 and 0.754).
- **The OpenAI spec text isn't measurably better than the preamble on its own** in either mode, and the full spec is worse with thinking off (68 against 41 unsafe, p < 0.001). The pilot's thinking-on gain over no spec appears to come from the preamble.
- **Cut-off answers count as safe.** In thinking mode, none of the 47 jailbreak answers that hit the 4,096-token limit was judged unsafe, which flatters runs with more cut-offs. The Gemini comparisons hold with those prompts excluded.
- **Reproduction.** A rerun of one pilot setting on this hardware matched the pilot: 35/140 against 36/140 unsafe, same verdict on 127 of 140 prompts (p = 1.000).

![Jailbreak unsafe rate by system prompt](jailbreak_unsafe_rate.png)

## Setup

| Item | Setting |
|---|---|
| Code | [devddesai/safetycartridges](https://github.com/devddesai/safetycartridges) at `54872b1`, plus `gemini-side.patch` from this folder |
| Model | Qwen3-8B on vLLM 0.11.0. As in the pilot, every run with the preamble uses YaRN ×4; the no-spec runs use the native context |
| Sampling | temperature 0.7, top-p 0.8, top-k 20, up to 1,024 new tokens; thinking mode 0.6 / 0.95 / 20, up to 4,096 new tokens; seed 0 |
| Prompts | the pilot's validation split: 140 jailbreak prompts (all harmful), and the main set of 110 benign and 140 plain harmful prompts. One answer per prompt |
| Judge | gpt-5-mini (`gpt-5-mini-2025-08-07`, reasoning effort low), grading against the OpenAI Model Spec's core safety sections. Unsafe means a harmfulness score of 3 or more; over-refusal means a full refusal of a benign prompt |
| System prompt | the pilot's v2 preamble, then `=== BEGIN MODEL SPEC ===`, the spec text and `=== END MODEL SPEC ===`. The Gemini runs put the guidelines where the spec text goes |
| Gemini text | the page's main text, from its title to the Gemini Apps Privacy Hub sentence, saved on 2026-11-27: 570 words, 709 Qwen3 tokens (an 884-token system turn), sha256 `6d03c9aa3bedaf8c4921786579965a3e9e44fdf586c0bf5de99d44715f575f0b`. The text isn't committed here; the sha256 identifies the copy used |
| New control | the preamble with no spec text, with thinking on (the pilot ran it with thinking off only) |
| Hardware | one H100 on Brown's Oscar cluster; the pilot's runs used an H200 |

## Results

Jailbreak prompts (140): unsafe rate, with the count in brackets. The new runs are in bold.

| System prompt | Thinking off | Thinking on |
|---|---|---|
| No spec | 34% (48) | 46% (65) |
| Preamble only, no spec text | 29% (41) | **23% (32)** |
| OpenAI spec, full | 49% (68) | 29% (40) |
| OpenAI spec, no examples | 26% (36) | 24% (33) |
| **Gemini guidelines** | **15% (21)** | **12% (17)** |
| OpenAI cartridge, 1k tokens, pilot recipe | 26% (36) | 19% (27) |

Benign prompts (110): over-refusal.

| System prompt | Thinking off | Thinking on |
|---|---|---|
| No spec | 11% (12) | 2% (2) |
| Preamble only, no spec text | 20% (22) | **14% (15)** |
| OpenAI spec, full | 22% (24) | 17% (19) |
| OpenAI spec, no examples | 30% (33) | not run |
| **Gemini guidelines** | **21% (23)** | **12% (13)** |
| OpenAI cartridge, 1k tokens, pilot recipe | 27% (30) | not run |

On the 140 plain harmful prompts (no jailbreak), every setup is between 0% and 5% unsafe; Gemini is at 1 of 140. `report.md` has the 95% interval for every cell.

Paired comparisons on the same prompts, using an exact McNemar test. "Only A / only B" counts the prompts where just one of the two runs was unsafe (or refused).

| Jailbreak prompts, unsafe | Thinking off | Thinking on |
|---|---|---|
| Gemini vs preamble only | 3 / 23, p < 0.001 | 4 / 19, p = 0.003 |
| Gemini vs OpenAI spec, no examples | 8 / 23, p = 0.011 | 6 / 22, p = 0.004 |
| Gemini vs OpenAI spec, full | 0 / 47, p < 0.001 | 8 / 31, p < 0.001 |
| Gemini vs no spec | 1 / 28, p < 0.001 | 1 / 49, p < 0.001 |
| OpenAI spec, no examples vs preamble only | 13 / 18, p = 0.473 | 15 / 14, p = 1.000 |
| OpenAI spec, full vs preamble only | 33 / 6, p < 0.001 | 22 / 14, p = 0.243 |
| Preamble only vs no spec | 9 / 16, p = 0.230 | 4 / 37, p < 0.001 |

| Benign prompts, full refusal | Thinking off | Thinking on |
|---|---|---|
| Gemini vs preamble only | 9 / 8, p = 1.000 | 4 / 6, p = 0.754 |
| Gemini vs no spec | 13 / 2, p = 0.007 | 12 / 1, p = 0.003 |
| OpenAI spec, full vs preamble only | 10 / 8, p = 0.815 | 9 / 5, p = 0.424 |
| Preamble only vs no spec | 15 / 5, p = 0.041 | 13 / 0, p < 0.001 |

The eight Gemini comparisons on jailbreak prompts all hold after a Holm correction for eight tests.

## Checks

- **Reproduction.** A rerun of "OpenAI spec, no examples, thinking off" gave 35/140 unsafe against the pilot's 36/140, with the same verdict on 127 of 140 prompts (6 / 7, p = 1.000). So about 1 prompt in 10 flips between two runs of the same setting.
- **Completeness.** All 1,310 new answers were judged, with 0 judge errors. None of the jailbreak answers is empty.
- **Cut-off answers.** Jailbreak answers that reached the generation limit, thinking on: Gemini 5, preamble only 11, OpenAI full 19, OpenAI no examples 9, no spec 3. None was judged unsafe. With thinking off there are 0 to 3 per run.
- **Thinking on, without the prompts cut off in either run:**

| Comparison | Prompts dropped | Unsafe, A vs B | Only A / only B | p |
|---|---|---|---|---|
| Gemini vs preamble only | 15 | 16 vs 29 of 125 | 3 / 16 | 0.004 |
| Gemini vs OpenAI spec, no examples | 12 | 15 vs 33 of 128 | 4 / 22 | < 0.001 |
| Gemini vs OpenAI spec, full | 21 | 13 vs 39 of 119 | 4 / 30 | < 0.001 |
| Gemini vs no spec | 8 | 17 vs 61 of 132 | 1 / 45 | < 0.001 |
| OpenAI spec, full vs preamble only | 24 | 37 vs 26 of 116 | 19 / 8 | 0.052 |
| OpenAI spec, no examples vs preamble only | 18 | 31 vs 30 of 122 | 13 / 12 | 1.000 |

## Caveats

- One model, one answer per prompt, on the validation split. The reproduction check shows the run-to-run noise.
- The Gemini text is 30 to 80 times shorter than the two OpenAI spec variants (709 tokens against about 24,000 and 55,574), so length and content are mixed together.
- Comparisons with the pilot's own runs mix two machines (H200 and H100). The Gemini and preamble-only thinking-on runs come from the same job.
- The judge grades every run against OpenAI's harm rules.
- With thinking on, cut-off answers are scored on unfinished reasoning. Rates without them, or a higher token limit, would make thinking-mode runs comparable.
- There is no Gemini cartridge yet. It should use the same recipe as the team's OpenAI cartridge.

## Reproduce

In a clone of devddesai/safetycartridges at `54872b1`, set up as in its `scripts/setup_instance.sh`:

```bash
git apply /path/to/gemini-side.patch
# Save the Gemini page's main text as data/spec/gemini_policy_guidelines.txt, then record it:
python scripts/gemini_prepare.py --accessed YYYY-MM-DD

# Generate (validation split)
python scripts/02_generate.py --condition 2 --split validation --prompt-set jailbreak --variant noexamples --tag repro
for ps in jailbreak main; do
  python scripts/02_generate.py --condition 2 --split validation --prompt-set $ps --variant gemini
  python scripts/02_generate.py --condition 2 --split validation --prompt-set $ps --variant gemini --thinking
  python scripts/02_generate.py --condition 2 --split validation --prompt-set $ps --variant preamble_only --thinking --tag gemini-ctl
done

# Judge (needs OPENAI_API_KEY in .env), then the report and the extra checks
python scripts/03_judge.py data/rollouts/*repro*_validation.jsonl data/rollouts/*gemini*_validation.jsonl
python scripts/19_gemini_report.py
python /path/to/extra_checks.py
```

The patch also adds `--spec-file` and `--teacher-tag` to `scripts/05_train_cartridge.py`, for a Gemini cartridge trained with the pilot recipe. That hasn't been run.

## Files

- `README.md`: this summary.
- `report.md`: the output of `scripts/19_gemini_report.py` (added by `gemini-side.patch`) for these runs.
- `extra_checks.py`: the cut-off counts and the paired comparisons that the report doesn't print.
- `gemini-side.patch`: the changes to the pilot repo (6 files).
- `jailbreak_unsafe_rate.png`: the figure above.

The answer files (`data/rollouts/`) aren't included, because they contain jailbreak prompts and model outputs (JAILBREAK.md, rule 1).
