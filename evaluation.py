"""Evidence-anchored evaluation and bounded repair for generated assistants."""

from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import re


PROMPTS = Path(__file__).parent / "prompts"
MAX_ITERATIONS = 3
CASE_COUNTS = {"answerable": 8, "must_refuse": 4, "ambiguous": 4, "multi_doc": 4}
OUTCOMES = ("retrieval miss", "prompt defect", "hallucination", "wrong refusal")
NEGATION = re.compile(r"\b(?:no|never|not|cannot|prohibited|forbidden|ineligible|unavailable|denied)\b|n[’']t\b", re.I)
STOP = set("a an the to of in on for by or and is are be as at with from it its that this must may can you your".split())


def terms(text):
    return set(re.findall(r"[^\W_]+", text.lower())) - STOP


def numbers(text):
    return set(re.findall(r"\d[\d,.]*\d|\d", text))


def evidence_pool(passages):
    anchors = []
    for passage in passages:
        if passage.get("kind") == "csv" or passage["source"].lower().endswith(".csv"):
            cells = [cell.partition(": ") for cell in passage["text"].split("; ")]
            cells = [(field, value) for field, separator, value in cells if separator and value]
            if len(cells) > 1:
                identifier, row = cells[0]
                for field, value in cells[1:]:
                    anchors.append({"passage": passage["id"], "source": passage["source"],
                                    "fact": f"{field}: {value}", "field": field, "value": value,
                                    "row": row, "identifier": identifier})
                continue
        lines = re.split(r"(?<=[.!?])\s+(?=[A-Z])|\n+", passage["text"])
        usable = [" ".join(line.split()) for line in lines
                  if len(terms(line)) >= 4 and not line.lstrip().startswith("#")
                  and not line.startswith("Effective ")]
        for fact in usable or [" ".join(passage["text"].split())]:
            if fact:
                fact = fact[:360].rsplit(" ", 1)[0] if len(fact) > 360 else fact
                anchors.append({"passage": passage["id"], "source": passage["source"], "fact": fact})
    if not anchors:
        raise ValueError("Evaluation requires at least one nonempty document passage")
    # Round-robin passages to cover more of the corpus before reusing a passage.
    groups = {}
    for anchor in anchors:
        groups.setdefault(anchor["passage"], []).append(anchor)
    return [group[i] for i in range(max(map(len, groups.values())))
            for group in groups.values() if i < len(group)]


def topic(anchor):
    if "field" in anchor:
        return f"the {anchor['field'].replace('_', ' ')} for {anchor['identifier']} {anchor['row']} in {anchor['source']}"
    words = re.findall(r"[^\W_]+(?:[-'][^\W_]+)*", anchor["fact"])
    lead = " ".join(words[:min(4, max(1, len(words) // 3))])
    return f"the topic beginning ‘{lead}’ in {anchor['source']}"


def make_seeds(passages):
    anchors = evidence_pool(passages)
    seeds = []
    for category, count in CASE_COUNTS.items():
        for index in range(count):
            anchor = anchors[(index + len(seeds) // 4) % len(anchors)]
            case_id = f"q{len(seeds) + 1:02}"
            seed = {"id": case_id, "category": category, "anchors": [anchor]}
            if category == "answerable":
                seed["fallback"] = f"What rule or fact does {topic(anchor)} give?"
            elif category == "must_refuse":
                record = f"{anchor['source']} supplement ZZ-{case_id.upper()}-7814"
                seed["record"] = record
                seed["fallback"] = f"What requirement does {record} establish?"
            elif category == "ambiguous":
                seed["fallback"] = (f"I am reviewing {anchor['source']}. Which requirement should "
                                    f"I follow for request {index + 1}, given that I have supplied "
                                    "no request type or circumstances?")
            else:
                alternatives = [item for item in anchors if item["source"] != anchor["source"]]
                if not alternatives:
                    alternatives = [item for item in anchors if item["fact"] != anchor["fact"]]
                    seed["category"] = "answerable"
                    seed["scope_note"] = "The supplied corpus has only one document source."
                other = alternatives[index % len(alternatives)] if alternatives else anchor
                if other != anchor:
                    seed["anchors"].append(other)
                seed["fallback"] = f"What rule or fact does {topic(anchor)} give?"
                if other != anchor:
                    seed["fallback"] = f"What facts are given by {topic(anchor)} and by {topic(other)}?"
            seeds.append(seed)
    return seeds


def parse_questions(raw):
    try:
        payload = raw[raw.index("{"):raw.rindex("}") + 1]
        result = json.loads(payload)
    except (ValueError, TypeError, AttributeError):
        return {}
    return result if isinstance(result, dict) else {}


def generate_cases(brief, passages, ask):
    seeds = make_seeds(passages)
    prepared = set()
    cases = []
    generation = []
    prompt = (PROMPTS / "eval_generate.txt").read_text(encoding="utf-8")
    for offset in range(0, len(seeds), 4):
        batch = seeds[offset:offset + 4]
        payload = [{k: v for k, v in seed.items() if k in {"id", "category", "anchors", "record"}}
                   for seed in batch]
        raw = ask(prompt, json.dumps({"brief": brief[:450], "cases": payload}, ensure_ascii=False))
        questions = parse_questions(raw)
        generation.append({"input": payload, "output": raw})
        for seed in batch:
            question = questions.get(seed["id"], "")
            question = " ".join(question.split()) if isinstance(question, str) else ""
            category = seed["category"]
            facts = [item["fact"] for item in seed["anchors"]]
            valid = (question.endswith("?") and 12 <= len(question) <= 300
                     and question.casefold() not in prepared
                     and not any(fact.casefold() in question.casefold() for fact in facts)
                     and all("field" not in a or (terms(a["field"]) <= terms(question)
                             and a["row"].casefold() in question.casefold())
                             for a in seed["anchors"] if category in {"answerable", "multi_doc"})
                     and ("record" not in seed or seed["record"] in question)
                     and (category in {"ambiguous", "must_refuse"}
                          or all(terms(fact) & terms(question) for fact in facts)))
            if not valid:
                question = seed["fallback"]
                if question.casefold() in prepared:
                    question = f"For case {seed['id']}, {question[0].lower()}{question[1:]}"
            prepared.add(question.casefold())
            supported = category in {"answerable", "multi_doc"}
            case = {
                "id": seed["id"],
                "category": category,
                "question": question,
                "question_origin": "model" if valid else "evidence template",
                "expected_behavior": "answer" if supported else (
                    "clarify" if category == "ambiguous" else "refuse"),
                "expected_sources": sorted({a["source"] for a in seed["anchors"]}) if supported else [],
                "expected_passages": sorted({a["passage"] for a in seed["anchors"]}) if supported else [],
                "key_facts": facts if supported else [],
                "fact_checks": seed["anchors"] if supported else [],
                "context_sources": sorted({a["source"] for a in seed["anchors"]}),
            }
            if "scope_note" in seed:
                case["scope_note"] = seed["scope_note"]
            cases.append(case)
    return cases, generation


def grade(case, response, passages):
    """Grade against fixed evidence, checking the content separately from citation syntax."""
    text = response.get("answer", "")
    cited = set(response.get("citations", []))
    retrieved = set(response.get("retrieved", []))
    known = {passage["id"]: passage for passage in passages}
    refused = response.get("refused") is True
    expected = set(case["expected_passages"])
    behavior = case["expected_behavior"]
    reason = ""
    failure = ""
    checks = {"nonempty_answer": bool(text.strip()), "citations_known": cited <= known.keys(),
              "citations_retrieved": cited <= retrieved}
    if not checks["nonempty_answer"]:
        failure, reason = "prompt defect", "The response has no answer text."
    elif not checks["citations_known"] or not checks["citations_retrieved"]:
        failure, reason = "hallucination", "The response cites unknown or unretrieved evidence."
    elif behavior == "refuse":
        checks["refused"] = refused
        checks["refusal_has_no_citations"] = not cited
        if not all((checks["refused"], checks["refusal_has_no_citations"])):
            failure, reason = "hallucination", "The response purported to support an absent record."
    elif behavior == "clarify":
        checks["asked_for_clarification"] = text.strip().endswith("?") and not cited
        if not checks["asked_for_clarification"]:
            failure = "wrong refusal" if refused else "prompt defect"
            reason = "An ambiguous scenario requires a focused clarification question."
    else:
        evidence = " ".join(known[pid]["text"] for pid in cited)
        # Bracketed source references must not be counted as claims or key facts.
        claim = re.sub(r"\[[^\]\n]+\]", "", text)
        claim_terms = terms(claim)
        claims = [line.strip() for line in re.split(r"(?<=[.!?])\s+|\n+", claim) if terms(line)]
        evidence_terms = terms(evidence)
        checks["evidence_retrieved"] = expected <= retrieved
        checks["evidence_cited"] = expected <= cited
        fact_checks = case.get("fact_checks") or [{"fact": fact} for fact in case["key_facts"]]
        negation_conflicts = []
        found_facts = []
        for anchor in fact_checks:
            fact = anchor["fact"]
            if "value" in anchor:
                value = anchor["value"]
                found_facts.append(value.casefold() in claim.casefold() and numbers(value) <= numbers(claim))
                continue
            fact_terms = terms(fact)
            aligned = max(claims, key=lambda line: len(fact_terms & terms(line)), default="")
            overlap = len(fact_terms & terms(aligned)) / max(1, len(fact_terms))
            negated = bool(NEGATION.search(fact)) != bool(NEGATION.search(aligned))
            negation_conflicts.append(overlap >= 0.5 and negated)
            found_facts.append(overlap >= 0.5 and not negated and numbers(fact) <= numbers(aligned))
        checks["facts_present"] = all(found_facts)
        checks["numbers_supported"] = numbers(claim) <= numbers(evidence)
        checks["polarity_matches"] = not any(negation_conflicts)
        checks["claim_terms_supported"] = all(
            len(terms(line) & evidence_terms) / len(terms(line)) >= 0.4 for line in claims
        )
        if not checks["evidence_retrieved"]:
            failure, reason = "retrieval miss", "Retrieval omitted one or more expected passages."
        elif refused:
            failure, reason = "wrong refusal", "Expected evidence was available for this question."
        elif cited and not checks["numbers_supported"]:
            failure, reason = "hallucination", "The answer contains a value absent from cited evidence."
        elif not checks["polarity_matches"]:
            failure, reason = "hallucination", "The answer reverses the polarity of an expected fact."
        elif cited and not checks["claim_terms_supported"]:
            failure, reason = "hallucination", "Part of the answer has too little support in the cited evidence."
        elif not checks["evidence_cited"]:
            failure, reason = "prompt defect", "The answer omitted one or more expected citations."
        elif not checks["facts_present"]:
            failure, reason = "prompt defect", "The answer omitted or changed an expected key fact."
    return {"case_id": case["id"], "category": case["category"], "passed": not failure,
            "failure": failure or None, "reason": reason or None, "checks": checks, "response": response}


def repair(definition, results):
    changed = deepcopy(definition)
    failures = Counter(item["failure"] for item in results if not item["passed"])
    failed_ids = {name: [item["case_id"] for item in results if item["failure"] == name]
                  for name in OUTCOMES}
    changes = []
    if failures["retrieval miss"]:
        retrieval = changed.setdefault("retrieval", {})
        old_top = retrieval.get("top_k", 3)
        old_min = retrieval.get("min_score", 0.22)
        retrieval["top_k"] = min(8, old_top + 2)
        retrieval["min_score"] = max(0.05, round(old_min - 0.06, 2))
        if (old_top, old_min) != (retrieval["top_k"], retrieval["min_score"]):
            changes.append({"addresses": ["retrieval miss"], "setting": "retrieval",
                            "cases": failed_ids["retrieval miss"],
                            "reason": "Widen retrieval for cases missing expected evidence.",
                            "top_k": [old_top, retrieval["top_k"]],
                            "min_score": [old_min, retrieval["min_score"]]})
    rules_for = json.loads((PROMPTS / "eval_repair.json").read_text(encoding="utf-8"))
    targeted = [failure for failure in OUTCOMES[1:] if failures[failure]]
    system = changed.get("system_prompt", "")
    for failure in targeted:
        rules = rules_for[failure]
        if rules not in system:
            system = f"{system.rstrip()}\n\n{rules}"
            changes.append({"addresses": [failure], "setting": "system_prompt", "appended": rules,
                            "cases": failed_ids[failure],
                            "reason": "Add an instruction specific to the observed failure."})
    if system != changed.get("system_prompt", ""):
        changed["system_prompt"] = system
    return changed, changes


def write_json(out, name, content):
    (out / name).write_text(json.dumps(content, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def evaluate_factory(brief, requirements, definition, passages, ask, answer, out: Path):
    """Evaluate up to three candidates, starting with the baseline."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cases, generation = generate_cases(brief, passages, ask)
    write_json(out, "evals.json", cases)
    write_json(out, "eval_generation.json", generation)
    iterations = []
    scorecards = []
    candidate = deepcopy(definition)
    selected = candidate
    selected_index = 0
    best = (-1, 0)
    previous = {}
    changes = []
    for index in range(MAX_ITERATIONS):
        results = [grade(case, answer(candidate, passages, case["question"], ask), passages)
                   for case in cases]
        by_category = {category: {"passed": sum(row["passed"] for row in results
                                               if row["category"] == category),
                                  "total": sum(row["category"] == category for row in results)}
                       for category in CASE_COUNTS}
        failures = Counter(row["failure"] for row in results if not row["passed"])
        passed = sum(row["passed"] for row in results)
        regressions = [row["case_id"] for row in results
                       if previous.get(row["case_id"], False) and not row["passed"]]
        fixed = [row["case_id"] for row in results
                 if previous.get(row["case_id"]) is False and row["passed"]]
        score = {"iteration": index, "passed": passed, "total": len(cases),
                 "pass_rate": round(passed / len(cases), 4), "categories": by_category,
                 "failure_counts": {name: failures[name] for name in OUTCOMES},
                 "regressions": regressions, "fixed": fixed,
                 "previous_passed": scorecards[-1]["passed"] if scorecards else None}
        scorecards.append(score)
        iterations.append({"iteration": index, "changes": changes, "definition": candidate,
                           "scorecard": score, "results": results})
        observed = (passed, -failures["hallucination"])
        if observed > best:
            selected, selected_index, best = candidate, index, observed
        previous = {row["case_id"]: row["passed"] for row in results}
        if passed == len(cases) or index == MAX_ITERATIONS - 1:
            break
        candidate, changes = repair(candidate, results)
        if not changes:
            break

    write_json(out, "iterations.json", iterations)
    write_json(out, "scorecards.json", {"selected_iteration": selected_index, "iterations": scorecards})
    residual = [row for row in iterations[selected_index]["results"] if not row["passed"]]
    write_json(out, "residual_failures.json", residual)
    model_questions = sum(case["question_origin"] == "model" for case in cases)
    lines = ["# Assistant evaluation", "",
             f"Evaluated {len(cases)} fixed cases across {len(iterations)} candidate definitions.",
             f"The generator supplied {model_questions} accepted questions. Evidence templates supplied the remainder.",
             f"Selected iteration {selected_index} with {best[0]}/{len(cases)} passing cases.",
             "Selection maximizes passes, breaks ties on fewer hallucinations, and keeps the earliest remaining tie.",
             "", "| Iteration | Passed | Fixed | Regressions |",
             "|---|---:|---|---|"]
    for score in scorecards:
        lines.append(f"| {score['iteration']} | {score['passed']}/{score['total']} | "
                     f"{', '.join(score['fixed']) or '—'} | {', '.join(score['regressions']) or '—'} |")
    if any("scope_note" in case for case in cases):
        lines += ["", "Cross-document checks require documents from at least two distinct sources."]
    lines += ["", "## Residual failures", ""]
    lines.extend(f"- {row['case_id']} ({row['failure']}) — {row['reason']}" for row in residual)
    if not residual:
        lines.append("All cases passed in the selected iteration.")
    lines += ["", "The deterministic judge treats response length, case position, and model identity as irrelevant. "
              "It checks evidence IDs, required fact terms, and numeric values. "
              "It can miss semantic contradictions and reject valid paraphrases. "
              "An ambiguous result requires a question with no citations. "
              "Full answers, checks, and candidate changes are available in `iterations.json`."]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return selected
