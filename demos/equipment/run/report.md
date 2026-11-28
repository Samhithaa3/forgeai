# Assistant evaluation

Evaluated 20 fixed cases across 3 candidate definitions.
The generator supplied 17 accepted questions. Evidence templates supplied the remainder.
Selected iteration 2 with 10/20 passing cases.
Selection maximizes passes, breaks ties on fewer hallucinations, and keeps the earliest remaining tie.

| Iteration | Passed | Fixed | Regressions |
|---|---:|---|---|
| 0 | 7/20 | — | — |
| 1 | 6/20 | q10 | q08, q09 |
| 2 | 10/20 | q05, q06, q07, q09 | — |

## Residual failures

- q02 (prompt defect) — The answer omitted or changed an expected key fact.
- q08 (wrong refusal) — Expected evidence was available for this question.
- q13 (prompt defect) — An ambiguous scenario requires a focused clarification question.
- q14 (prompt defect) — An ambiguous scenario requires a focused clarification question.
- q15 (prompt defect) — An ambiguous scenario requires a focused clarification question.
- q16 (prompt defect) — An ambiguous scenario requires a focused clarification question.
- q17 (prompt defect) — The answer omitted one or more expected citations.
- q18 (wrong refusal) — Expected evidence was available for this question.
- q19 (wrong refusal) — Expected evidence was available for this question.
- q20 (prompt defect) — The answer omitted or changed an expected key fact.

The deterministic judge treats response length, case position, and model identity as irrelevant. It checks evidence IDs, required fact terms, and numeric values. It can miss semantic contradictions and reject valid paraphrases. An ambiguous result requires a question with no citations. Full answers, checks, and candidate changes are available in `iterations.json`.
