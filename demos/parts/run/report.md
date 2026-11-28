# Assistant evaluation

Evaluated 20 fixed cases across 3 candidate definitions.
The generator supplied 15 accepted questions. Evidence templates supplied the remainder.
Selected iteration 2 with 11/20 passing cases.
Selection maximizes passes, breaks ties on fewer hallucinations, and keeps the earliest remaining tie.

| Iteration | Passed | Fixed | Regressions |
|---|---:|---|---|
| 0 | 8/20 | — | — |
| 1 | 8/20 | q01, q08 | q04, q07 |
| 2 | 11/20 | q04, q05, q07 | — |

## Residual failures

- q02 (wrong refusal) — Expected evidence was available for this question.
- q13 (prompt defect) — An ambiguous scenario requires a focused clarification question.
- q14 (prompt defect) — An ambiguous scenario requires a focused clarification question.
- q15 (prompt defect) — An ambiguous scenario requires a focused clarification question.
- q16 (prompt defect) — An ambiguous scenario requires a focused clarification question.
- q17 (wrong refusal) — Expected evidence was available for this question.
- q18 (prompt defect) — The answer omitted one or more expected citations.
- q19 (wrong refusal) — Expected evidence was available for this question.
- q20 (wrong refusal) — Expected evidence was available for this question.

The deterministic judge treats response length, case position, and model identity as irrelevant. It checks evidence IDs, required fact terms, and numeric values. It can miss semantic contradictions and reject valid paraphrases. An ambiguous result requires a question with no citations. Full answers, checks, and candidate changes are available in `iterations.json`.
