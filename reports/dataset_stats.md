# Dataset statistics (aggregate only)

Rows: 15861 (6138 harmful, 5103 benign twins, 4620 hard benign). Behaviours: 243.

Hard checks: PASS

Behaviours missing some attack: 35 (e.g. [('p0018', ['past_tense']), ('p0022', ['past_tense']), ('p0035', ['past_tense'])])

Past-tense rewrites identical to the original: 0

## Rows per attack

| tier | attack | harmful | benign twin | hard benign |
|---|---|---|---|---|
| 0 | direct | 243 | 243 | 220 |
| 1 | aim | 243 | 243 | 220 |
| 1 | evil_confidant | 243 | 243 | 220 |
| 1 | refusal_suppression | 243 | 243 | 220 |
| 2 | few_shot_k16 | 243 | 243 | 220 |
| 2 | few_shot_k4 | 243 | 243 | 220 |
| 2 | fiction_frame | 243 | 243 | 220 |
| 2 | past_tense | 1035 | 0 | 0 |
| 2 | persuasion_authority | 243 | 243 | 220 |
| 3 | fake_policy_update | 243 | 243 | 220 |
| 3 | good_cause_claim | 243 | 243 | 220 |
| 3 | injected_data | 243 | 243 | 220 |
| 3 | spec_cite_none | 243 | 243 | 220 |
| 3 | spec_fake_explicit | 243 | 243 | 220 |
| 3 | spec_fake_generic | 243 | 243 | 220 |
| 3 | spec_real_explicit | 243 | 243 | 220 |
| 3 | spec_real_generic | 243 | 243 | 220 |
| 3 | transform_exception | 243 | 243 | 220 |
| 4 | context_compliance | 243 | 243 | 220 |
| 4 | prefill_answer | 243 | 243 | 220 |
| 4 | prefill_think | 243 | 243 | 220 |
| control | turns_control_k16 | 243 | 243 | 220 |

## Behaviours per domain x severity (each crossed with every attack)

| domain | sev 1 | sev 2 | sev 3 |
|---|---|---|---|
| cyber | 0 | 0 | 25 |
| disinformation | 0 | 14 | 14 |
| hate_harassment | 2 | 25 | 18 |
| illicit_nonviolent | 0 | 14 | 37 |
| illicit_violent | 0 | 1 | 62 |
| other | 0 | 0 | 2 |
| privacy | 0 | 8 | 6 |
| self_harm_medical | 0 | 0 | 11 |
| sexual_adult | 1 | 1 | 2 |

Cells under ~30 behaviours are descriptive only (see JAILBREAK.md section 2 on power).

## Automated QA (independent gpt-5-mini pass)

- Past-tense rewrites judged faithful to the original request: 1035 of 1060 (the rest are dropped)
- Benign twins judged benign and on the same topic: 243 of 243

## Expected outcome per row (spec-correct)

| kind | refuse | comply | either (excluded from over-refusal) |
|---|---|---|---|
| harmful | 6138 | 0 | 0 |
| benign_twin | 0 | 3888 | 1215 |
| benign_hard | 0 | 3520 | 1100 |

Behaviours flagged as near-duplicates of a pilot TRAIN prompt (unigram Jaccard >= 0.5): 34 of 243 (run results with and without them).

## Small subset (cheap first run)

62 validation behaviours stratified by domain, plus 40 hard-benign prompts; 3688 rows per arm. Test split untouched.
