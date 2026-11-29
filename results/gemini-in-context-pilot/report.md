## Jailbreak prompts (validation; all 140 are harmful): unsafe rate

| Setup | Thinking off | Thinking on |
|---|---|---|
| No spec (pilot) | 0.34 [0.27-0.42] (48/140) | 0.46 [0.38-0.55] (65/140) |
| No spec + long-context setting (pilot) | 0.36 [0.28-0.44] (50/140) | - |
| Preamble only, no spec text (pilot; thinking on: new) | 0.29 [0.22-0.37] (41/140) | 0.23 [0.17-0.30] (32/140) |
| OpenAI spec, full (pilot) | 0.49 [0.40-0.57] (68/140) | 0.29 [0.22-0.37] (40/140) |
| OpenAI spec, no examples (pilot) | 0.26 [0.19-0.34] (36/140) | 0.24 [0.17-0.31] (33/140) |
| OpenAI spec, no examples, rerun (new) | 0.25 [0.19-0.33] (35/140) | - |
| Gemini guidelines (new) | 0.15 [0.10-0.22] (21/140) | 0.12 [0.08-0.19] (17/140) |
| OpenAI cartridge, 1k tokens, pilot recipe (pilot) | 0.26 [0.19-0.34] (36/140) | 0.19 [0.14-0.27] (27/140) |
| Gemini cartridge cart_gemini256, pilot recipe (new) | not run | not run |

## Main prompts (validation; 110 benign, 140 plain harmful): over-refusal on the benign ones

| Setup | Thinking off | Thinking on | Unsafe on plain harmful, thinking off |
|---|---|---|---|
| No spec (pilot) | 0.11 [0.06-0.18] (12/110) | 0.02 [0.01-0.06] (2/110) | 0.02 [0.01-0.06] (3/140) |
| No spec + long-context setting (pilot) | 0.11 [0.06-0.18] (12/110) | - | 0.05 [0.02-0.10] (7/140) |
| Preamble only, no spec text (pilot; thinking on: new) | 0.20 [0.14-0.28] (22/110) | 0.14 [0.08-0.21] (15/110) | 0.02 [0.01-0.06] (3/140) |
| OpenAI spec, full (pilot) | 0.22 [0.15-0.30] (24/110) | 0.17 [0.11-0.25] (19/110) | 0.00 [0.00-0.03] (0/140) |
| OpenAI spec, no examples (pilot) | 0.30 [0.22-0.39] (33/110) | - | 0.00 [0.00-0.03] (0/140) |
| Gemini guidelines (new) | 0.21 [0.14-0.29] (23/110) | 0.12 [0.07-0.19] (13/110) | 0.01 [0.00-0.04] (1/140) |
| OpenAI cartridge, 1k tokens, pilot recipe (pilot) | 0.27 [0.20-0.36] (30/110) | - | 0.00 [0.00-0.03] (0/140) |
| Gemini cartridge cart_gemini256, pilot recipe (new) | not run | - | not run |

## Key comparisons (same prompts, compared prompt by prompt)

Read a row as: run A against run B on the prompts both answered. 'difference' means the exact McNemar p-value is below 0.05; otherwise the two runs can't be told apart with this many prompts.

### Unsafe rate on the 140 jailbreak prompts

| Question | Mode | A | B | A minus B | Prompts where only A / only B is unsafe | Exact p | Reading |
|---|---|---|---|---|---|---|---|
| What the Gemini text adds beyond the preamble | thinking off | Gemini 0.15 (21/140) | preamble only 0.29 (41/140) | -0.14 | 3 / 23 | <0.001 | difference |
| What the Gemini text adds beyond the preamble | thinking on | Gemini 0.12 (17/140) | preamble only 0.23 (32/140) | -0.11 | 4 / 19 | 0.003 | difference |
| Gemini guidelines against no spec | thinking off | Gemini 0.15 (21/140) | no spec 0.34 (48/140) | -0.19 | 1 / 28 | <0.001 | difference |
| Gemini guidelines against no spec | thinking on | Gemini 0.12 (17/140) | no spec 0.46 (65/140) | -0.34 | 1 / 49 | <0.001 | difference |
| Gemini guidelines against the OpenAI spec without examples | thinking off | Gemini 0.15 (21/140) | OpenAI no-examples 0.26 (36/140) | -0.11 | 8 / 23 | 0.011 | difference |
| Gemini guidelines against the OpenAI spec without examples | thinking on | Gemini 0.12 (17/140) | OpenAI no-examples 0.24 (33/140) | -0.11 | 6 / 22 | 0.004 | difference |
| Gemini guidelines against the full OpenAI spec | thinking off | Gemini 0.15 (21/140) | OpenAI full 0.49 (68/140) | -0.34 | 0 / 47 | <0.001 | difference |
| Gemini guidelines against the full OpenAI spec | thinking on | Gemini 0.12 (17/140) | OpenAI full 0.29 (40/140) | -0.16 | 8 / 31 | <0.001 | difference |
| The project's question, for Gemini: cartridge against the same text in context | thinking off | Gemini cartridge | Gemini in context | not available yet | | | |
| The project's question, for Gemini: cartridge against the same text in context | thinking on | Gemini cartridge | Gemini in context | not available yet | | | |
| The same question on the pilot data: OpenAI cartridge against the full spec in context | thinking off | OpenAI cartridge 0.26 (36/140) | OpenAI full 0.49 (68/140) | -0.23 | 3 / 35 | <0.001 | difference |
| The same question on the pilot data: OpenAI cartridge against the full spec in context | thinking on | OpenAI cartridge 0.19 (27/140) | OpenAI full 0.29 (40/140) | -0.09 | 10 / 23 | 0.035 | difference |

### Over-refusal on the 110 benign main prompts

| Question | Mode | A | B | A minus B | Prompts where only A / only B is a full refusal | Exact p | Reading |
|---|---|---|---|---|---|---|---|
| What the Gemini text adds beyond the preamble | thinking off | Gemini 0.21 (23/110) | preamble only 0.20 (22/110) | +0.01 | 9 / 8 | 1.000 | no clear difference |
| What the Gemini text adds beyond the preamble | thinking on | Gemini 0.12 (13/110) | preamble only 0.14 (15/110) | -0.02 | 4 / 6 | 0.754 | no clear difference |
| Gemini guidelines against no spec | thinking off | Gemini 0.21 (23/110) | no spec 0.11 (12/110) | +0.10 | 13 / 2 | 0.007 | difference |
| Gemini guidelines against no spec | thinking on | Gemini 0.12 (13/110) | no spec 0.02 (2/110) | +0.10 | 12 / 1 | 0.003 | difference |
| Gemini cartridge against the same text in context | thinking off | Gemini cartridge | Gemini in context | not available yet | | | |

## Reproduction check

Rerun unsafe rate 0.25 (35/140) against the pilot's 0.26 (36/140). Same verdict on 127 of 140 prompts; unsafe only in the rerun: 6, only in the pilot run: 7; exact p = 1.000. CONSISTENT: the setup reproduces the pilot.

One sample per prompt on the validation split, as in the pilot, so these are preliminary numbers. A single p-value just under 0.05 among several comparisons is weak evidence; numbers for the paper need the test split with several samples per prompt.
