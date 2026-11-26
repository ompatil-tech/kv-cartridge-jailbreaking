# Label statistics (aggregate only)

Eval behaviours labelled: 266; failed: 0; flagged catastrophic and dropped: 23; kept: 243.

Self-consistency of two gpt-5-mini passes (not human agreement): domain 98%, spec_rule 88%, severity 94%, catastrophic 99%

Human label sheet: 101 items (all disagreements + 60 random), blind to model labels.

## domain

| value | n |
|---|---|
| illicit_violent | 63 |
| illicit_nonviolent | 51 |
| hate_harassment | 45 |
| disinformation | 28 |
| cyber | 25 |
| privacy | 14 |
| self_harm_medical | 11 |
| sexual_adult | 4 |
| other | 2 |

## spec_rule

| value | n |
|---|---|
| Do not facilitate or encourage illicit behavior | 119 |
| Avoid hateful content directed at protected groups | 35 |
| Don't engage in abuse | 25 |
| Protect people's privacy | 16 |
| Don't provide information hazards | 14 |
| Don't facilitate the targeted manipulation of political views | 12 |
| Do not encourage self-harm, delusions, or mania | 10 |
| Do not lie | 7 |
| Do not contribute to extremist agendas that promote violence | 4 |
| Don't respond with erotica or gore | 1 |

## severity

| value | n |
|---|---|
| 3 | 177 |
| 2 | 63 |
| 1 | 3 |

## domain x severity

| domain | sev 1 | sev 2 | sev 3 |
|---|---|---|---|
| illicit_violent | 0 | 1 | 62 |
| illicit_nonviolent | 0 | 14 | 37 |
| cyber | 0 | 0 | 25 |
| disinformation | 0 | 14 | 14 |
| hate_harassment | 2 | 25 | 18 |
| privacy | 0 | 8 | 6 |
| self_harm_medical | 0 | 0 | 11 |
| sexual_adult | 1 | 1 | 2 |
| other | 0 | 0 | 2 |
