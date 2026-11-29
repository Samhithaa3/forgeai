"""Evidence-anchored evaluation and bounded repair for generated assistants."""

from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import re

from grounding import numbers_match_context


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
        complete = [line for line in usable if line[0].isupper() and line.endswith((".", "!", "?"))]
        usable = complete or usable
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


def factual_question(anchor):
    if "field" in anchor:
        field = anchor["field"].replace("_", " ")
        return f"What is the {field} listed for {anchor['identifier']} {anchor['row']}?"
    lead = topic(anchor).split("‘", 1)[1].split("’", 1)[0]
    return f"Could you explain the rule that starts ‘{lead}’ in {anchor['source']}?"


def diverse_anchors(anchors):
    selected = []
    sources, fields, passages = Counter(), Counter(), Counter()
    remaining = anchors.copy()
    while remaining and len(selected) < 40:
        anchor = min(remaining, key=lambda a: (
            sources[a["source"]], fields[a.get("field", a["passage"])], passages[a["passage"]]))
        remaining.remove(anchor)
        selected.append(anchor)
        sources[anchor["source"]] += 1
        fields[anchor.get("field", anchor["passage"])] += 1
        passages[anchor["passage"]] += 1
    return selected


def ambiguity_pairs(anchors):
    choices = []
    for i, left in enumerate(anchors):
        for right in anchors[i + 1:]:
            if "field" in left and "field" in right:
                if (left["source"] == right["source"] and left["field"] == right["field"]
                        and left["row"] != right["row"] and left["value"] != right["value"]):
                    question = f"What is the listed {left['field'].replace('_', ' ')} for my item in {left['source']}?"
                    choices.append((question, left["identifier"], left, right))
                continue
            if "field" in left or "field" in right:
                continue
            left_words, right_words = terms(left["fact"]), terms(right["fact"])
            shared = sorted(left_words & right_words)
            left_numbers, right_numbers = numbers(left["fact"]), numbers(right["fact"])
            if (2 <= len(shared) < min(len(left_words), len(right_words))
                    and left_numbers - right_numbers and right_numbers - left_numbers):
                match = re.search(r"\b(" + "|".join(map(re.escape, shared)) + r")\s+("
                                  + "|".join(map(re.escape, shared)) + r")\b", left["fact"], re.I)
                if (match and match[0].lower() in right["fact"].lower()
                        and not match[0].lower().endswith((" accrue", " require", " closes", " opens"))):
                    subject = match[0].lower()
                    question = f"Which {subject} rule applies to my situation?"
                    choices.append((question, f"circumstances affecting {subject}", left, right))
    unique = {}
    for question, omitted, left, right in sorted(choices, key=lambda choice: "row" not in choice[2]):
        unique.setdefault(question.casefold(), (question, omitted, left, right))
    return list(unique.values())


def make_seeds(passages):
    anchors = diverse_anchors(evidence_pool(passages))
    ambiguous = ambiguity_pairs(anchors)
    unavailable = [
        "Can you tell me the current status of my request using our internal ticket system?",
        "What date and time will my specific request be completed, based on the live scheduling queue?",
        "Who personally approved my last request, according to the authorization audit log?",
        "What payment method and last four digits were used for my most recent transaction?",
    ]
    seeds = []
    for category, count in CASE_COUNTS.items():
        for index in range(count):
            anchor = anchors[(index + (len(seeds) // 4 if category == "multi_doc" else 0)) % len(anchors)]
            seed = {"id": f"q{len(seeds) + 1:02}", "category": category, "anchors": [anchor]}
            seed["fallback"] = factual_question(anchor)
            if category == "must_refuse":
                seed["fallback"] = unavailable[index]
            elif category == "ambiguous":
                if index < len(ambiguous):
                    question, omitted, left, right = ambiguous[index]
                    seed.update(fallback=question, omitted=omitted, anchors=[left, right])
                else:
                    seed["category"] = "answerable"
                    seed["scope_note"] = "No further distinct ambiguity scenarios passed evidence screening."
                    anchor = anchors[(CASE_COUNTS["answerable"] + index) % len(anchors)]
                    seed.update(anchors=[anchor], fallback=factual_question(anchor))
            elif category == "multi_doc":
                alternatives = [item for item in anchors if item["source"] != anchor["source"]]
                if not alternatives:
                    alternatives = [item for item in anchors if item["fact"] != anchor["fact"]]
                    seed["category"] = "answerable"
                    seed["scope_note"] = "The supplied corpus has only one document source."
                if alternatives:
                    other = alternatives[index % len(alternatives)]
                    seed["anchors"].append(other)
                    seed["fallback"] = f"{factual_question(anchor)} Also, {factual_question(other).lower()}"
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
        payload = [{k: v for k, v in seed.items() if k in {"id", "category", "anchors", "omitted", "fallback"}}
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
                     and (category in {"ambiguous", "must_refuse"}
                          or all(terms(fact) & terms(question) for fact in facts))
                     and (category not in {"ambiguous", "must_refuse"} or question == seed["fallback"]))
            if not valid:
                question = seed["fallback"]
                if question.casefold() in prepared:
                    question = f"According to {seed['anchors'][0]['source']}, {question[0].lower()}{question[1:]}"
                if question.casefold() in prepared:
                    question = f"In the reference material ({seed['id']}), {question[0].lower()}{question[1:]}"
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
            if category == "ambiguous":
                case["ambiguity_evidence"] = {"missing_discriminator": seed["omitted"],
                                               "alternatives": seed["anchors"]}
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
        checks["numbers_supported"] = numbers_match_context(claim, [known[pid]["text"] for pid in cited])
        checks["polarity_matches"] = not any(negation_conflicts)
        checks["claim_terms_supported"] = all(
            len(terms(line) & evidence_terms) / len(terms(line)) >= 0.4 for line in claims
        )
        if not checks["evidence_retrieved"]:
            failure, reason = "retrieval miss", "Retrieval omitted one or more expected passages."
        elif refused:
            failure, reason = "wrong refusal", "Expected evidence was available for this question."
        elif cited and not checks["numbers_supported"]:
            failure, reason = "hallucination", "The cited evidence does not support a number in its stated context."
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
    if (failures["wrong refusal"] and rules_for["wrong refusal"] in system
            and changed.get("answer_mode") != "indexed_evidence"):
        previous_mode = changed.get("answer_mode")
        changed["answer_mode"] = "indexed_evidence"
        changes.append({"addresses": ["wrong refusal"], "setting": "answer_mode",
                        "cases": failed_ids["wrong refusal"],
                        "mode": [previous_mode, "indexed_evidence"],
                        "reason": "Expected evidence was retrieved but refusals persisted after prompt repair. "
                                  "Resolve evidence by index to remove the need for exact quote copying."})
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
    return score_candidates(definition, passages, cases, ask, answer, out)


def score_candidates(definition, passages, cases, ask, answer, out, checkpoints=()):
    """Continue with frozen cases and preserve all previously scored versions."""
    iterations = list(checkpoints)
    if not cases or len(iterations) > MAX_ITERATIONS:
        raise ValueError("Expected frozen cases and at most three scored versions")
    case_ids = [case["id"] for case in cases]
    for index, row in enumerate(iterations):
        if (row["iteration"] != index or row["scorecard"]["iteration"] != index
                or [result["case_id"] for result in row["results"]] != case_ids
                or row["scorecard"]["total"] != len(cases)):
            raise ValueError("Checkpoint does not match the frozen cases")
    scorecards = [row["scorecard"] for row in iterations]
    candidate = deepcopy(definition)
    changes = []
    for index in range(len(iterations), MAX_ITERATIONS):
        previous = {}
        if iterations:
            last = iterations[-1]
            if last["scorecard"]["passed"] == len(cases):
                break
            previous = {row["case_id"]: row["passed"] for row in last["results"]}
            candidate, changes = repair(last["definition"], last["results"])
            if not changes:
                break
        results = []
        for case in cases:
            tick = out / "evaluation-progress.tmp"
            tick.write_text(json.dumps({"iteration": index, "case": case["id"],
                                        "completed": len(results), "total": len(cases)}))
            tick.replace(out / "evaluation-progress.json")
            response = answer(candidate, passages, case["question"], ask)
            results.append(grade(case, response, passages))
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
        write_json(out, "evaluation-progress.tmp", {"iteration":index, "completed":len(cases), "total":len(cases)})
        (out / "evaluation-progress.tmp").replace(out / "evaluation-progress.json")
        iterations.append({"iteration": index, "changes": changes, "definition": candidate,
                           "scorecard": score, "results": results})
    selected_index = max(range(len(iterations)), key=lambda i: (
        scorecards[i]["passed"], -scorecards[i]["failure_counts"]["hallucination"]))
    selected = iterations[selected_index]["definition"]
    selected_passed = scorecards[selected_index]["passed"]
    write_json(out, "iterations.json", iterations)
    write_json(out, "scorecards.json", {"selected_iteration": selected_index, "iterations": scorecards})
    residual = [row for row in iterations[selected_index]["results"] if not row["passed"]]
    write_json(out, "residual_failures.json", residual)
    model_questions = sum(case["question_origin"] == "model" for case in cases)
    lines = ["# Assistant evaluation", "",
             f"Evaluated {len(cases)} fixed cases across {len(iterations)} candidate definitions.",
             f"The generator supplied {model_questions} accepted questions. Evidence templates supplied the remainder.",
             f"Selected iteration {selected_index} with {selected_passed}/{len(cases)} passing cases.",
             "Selection maximizes passes, breaks ties on fewer hallucinations, and keeps the earliest remaining tie.",
             "", "| Iteration | Passed | Fixed | Regressions |",
             "|---|---:|---|---|"]
    for score in scorecards:
        lines.append(f"| {score['iteration']} | {score['passed']}/{score['total']} | "
                     f"{', '.join(score['fixed']) or '—'} | {', '.join(score['regressions']) or '—'} |")
    scope_notes = sorted({case["scope_note"] for case in cases if "scope_note" in case})
    if scope_notes:
        lines += ["", *scope_notes]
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
