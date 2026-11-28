"""Evaluate a finished ForgeAI definition on unused document evidence."""

import argparse
import json
from pathlib import Path
import re

from evaluation import PROMPTS, evidence_pool, grade, parse_questions, terms, topic


def related(a, b):
    if "row" in a and "row" in b:
        return a["source"] == b["source"] and (
            a["row"].casefold() == b["row"].casefold()
            or a["field"].casefold() == b["field"].casefold())
    left, right = terms(a["fact"]), terms(b["fact"])
    # shortcut: lexical overlap screens near-duplicates, upgrade to semantic clustering for paraphrased corpora
    return bool(left and right) and len(left & right) / min(len(left), len(right)) >= 0.7


def blind_check(brief, passages, definition, dev_cases, ask, answer):
    """Score up to four new cases without feeding their results into release selection."""
    used = [anchor for case in dev_cases for anchor in (
        case.get("fact_checks") or [{"fact": fact} for fact in case.get("key_facts", [])])]
    candidates = evidence_pool(passages) if any(p["text"].strip() for p in passages) else []
    candidates.sort(key=lambda a: not bool(re.search(
        r"\b(only|except|unless|cannot|when|if|until|never|without|insufficient)\b", a["fact"], re.I)))
    chosen = []
    for anchor in candidates:
        if any(related(anchor, other) for other in used + chosen):
            continue
        if len(terms(anchor["fact"])) < 2:
            continue
        chosen.append(anchor)
        if len(chosen) == 4:
            break
    if not chosen:
        return {"status": "skipped", "reason": "No distinct unused evidence remained after overlap screening.",
                "total": 0, "passed": 0, "cases": [], "results": []}

    prompt = (PROMPTS / "eval_generate.txt").read_text(encoding="utf-8")
    seeds = [{"id": f"b{index:02}", "category": "answerable", "anchors": [anchor]}
             for index, anchor in enumerate(chosen, 1)]
    raw = ask(prompt, json.dumps({"brief": brief[:450], "cases": seeds}, ensure_ascii=False))
    questions = parse_questions(raw)
    seen = {case["question"].casefold() for case in dev_cases}
    cases = []
    results = []
    for seed, anchor in zip(seeds, chosen):
        question = questions.get(seed["id"], "")
        question = " ".join(question.split()) if isinstance(question, str) else ""
        valid = (12 <= len(question) <= 300 and question.endswith("?")
                 and question.casefold() not in seen
                 and anchor["fact"].casefold() not in question.casefold()
                 and bool(terms(question) & terms(anchor["fact"])))
        if "row" in anchor:
            valid = valid and terms(anchor["field"]) <= terms(question) and anchor["row"].casefold() in question.casefold()
        if not valid:
            question = f"What rule or fact does {topic(anchor)} give?"
        if question.casefold() in seen:
            continue
        seen.add(question.casefold())
        case = {"id": seed["id"], "category": "answerable", "question": question,
                "question_origin": "model" if valid else "evidence template",
                "expected_behavior": "answer", "expected_sources": [anchor["source"]],
                "expected_passages": [anchor["passage"]], "key_facts": [anchor["fact"]],
                "fact_checks": [anchor]}
        cases.append(case)
        results.append(grade(case, answer(definition, passages, question, ask), passages))
    return {"status": "complete" if len(cases) >= 3 else "limited" if cases else "skipped",
            "reason": None if len(cases) >= 3 else "Fewer than three distinct questions survived evidence screening.",
            "passed": sum(result["passed"] for result in results), "total": len(results),
            "cases": cases, "results": results, "generation": {"input": seeds, "output": raw}}


def write_blind(folder, result):
    from forge import write_json

    write_json(folder / "blind.json", result)
    lines = ["# Blind evidence check", ""]
    if result["total"]:
        lines.append(f"Passed {result['passed']} of {result['total']} cases using the already-selected definition.")
    if result.get("reason"):
        lines.append(result["reason"])
    lines.append("")
    lines.extend(f"- {row['case_id']} ({row['failure']}) — {row['reason']}"
                 for row in result["results"] if not row["passed"])
    lines += ["", "The cases use unused document facts selected by lexical overlap screening. "
              "The judge uses the same evidence checks as development evaluation."]
    (folder / "blind-report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    from factory import answer
    from forge import Model

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder

    def read(name):
        return json.loads((folder / name).read_text(encoding="utf-8"))

    if read("status.json")["status"] != "complete":
        parser.error("Supply a completed ForgeAI run folder.")
    checked = blind_check((folder / "brief.txt").read_text(encoding="utf-8"),
                          read("passages.json"), read("definition.json"), read("evals.json"),
                          Model(folder / "blind-model-calls.jsonl"), answer)
    write_blind(folder, checked)
    print((folder / "blind-report.md").read_text(encoding="utf-8"))
