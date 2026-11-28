"""Compare frozen evaluation cases with a regenerated agent after documents change."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from evaluation import evidence_pool, grade
from factory import answer, build, ingest
from forge import Model


def _read(folder, name):
    return json.loads((folder / name).read_text(encoding="utf-8"))


def _normalized(text):
    return " ".join(text.split())


def _by_source(passages):
    sources = defaultdict(list)
    for passage in passages:
        sources[passage["source"]].append(passage)
    return sources


def _snapshot_changes(old, new):
    changes = {}
    for source in sorted(old.keys() | new.keys()):
        before = [item["text"] for item in old.get(source, [])]
        after = [item["text"] for item in new.get(source, [])]
        if before != after:
            changes[source] = "added" if not before else "removed" if not after else "edited"
    return changes


def _compare_anchor(anchor, revised_sources, revised_cells):
    source = anchor["source"]
    passages = revised_sources.get(source, [])
    comparison = {"before": anchor, "after": None, "status": "support_changed"}
    if "field" in anchor:
        key = (source, anchor["identifier"], anchor["row"], anchor["field"])
        cells = revised_cells.get(key, [])
        if len(cells) == 1:
            comparison["after"] = cells[0]
            comparison["status"] = ("unchanged" if cells[0]["value"] == anchor["value"]
                                    else "stale_expectation")
        elif cells:
            comparison["candidates"] = cells
            comparison["reason"] = "The revised table contains duplicate row identifiers."
        else:
            comparison["reason"] = "The anchored field and row identifier are absent."
        return comparison

    # shortcut: exact excerpts only, review paraphrases and policy supersession manually.
    fact = _normalized(anchor["fact"])
    matches = [item for item in passages if fact in _normalized(item["text"])]
    if matches:
        match = next((item for item in matches if item["id"] == anchor["passage"]), matches[0])
        comparison["after"] = {**anchor, "passage": match["id"]}
        comparison["status"] = "unchanged"
    else:
        same_id = next((item for item in passages if item["id"] == anchor["passage"]), None)
        comparison["observed_passage"] = same_id
        comparison["reason"] = "The original exact excerpt is absent from the revised source."
    return comparison


def _replay_case(case, previous, response, passages, sources, cells, changes):
    anchors = [_compare_anchor(anchor, sources, cells) for anchor in case.get("fact_checks", [])]
    result = {"case_id": case["id"], "question": case["question"], "expected_behavior": case["expected_behavior"],
              "prior_grade": previous, "revised_response": response, "evidence": anchors, "grade": None}
    changed = {item["status"] for item in anchors} - {"unchanged"}
    if changed:
        result["status"] = "support_changed" if "support_changed" in changed else "stale_expectation"
        return result
    if not anchors and case["expected_behavior"] == "answer":
        result["status"] = "needs_review"
        result["note"] = "The saved case does not include traceable fact anchors."
        return result
    current_case = dict(case)
    if anchors:
        current_case["expected_passages"] = sorted({item["after"]["passage"] for item in anchors})
    current = grade(current_case, response, passages)
    result["grade"] = current
    if changes and not anchors:
        result["note"] = "Refusal and clarification checks lack a positive source anchor. Inspect revised retrieval if scope changed."
        if not current["passed"]:
            result["status"] = "needs_review"
            return result
    if previous is None:
        result["status"] = "passed" if current["passed"] else "failed"
    elif current["passed"]:
        result["status"] = "passed" if previous["passed"] else "recovered"
    else:
        result["status"] = "regression" if previous["passed"] else "still_failing"
    return result


def replay(saved_run, new_docs, ask, case_id=None):
    cases = _read(saved_run, "evals.json")
    if case_id is not None:
        cases = [case for case in cases if case["id"] == case_id]
        if not cases:
            raise ValueError(f"No saved case has ID {case_id!r}")
    selected = _read(saved_run, "scorecards.json")["selected_iteration"]
    iterations = _read(saved_run, "iterations.json")
    previous = {row["case_id"]: row for row in iterations[selected]["results"]}
    original = _by_source(_read(saved_run, "passages.json"))
    passages = ingest(new_docs)
    revised = _by_source(passages)
    changes = _snapshot_changes(original, revised)
    cells = defaultdict(list)
    for anchor in evidence_pool(passages) if passages else []:
        if "field" in anchor:
            key = (anchor["source"], anchor["identifier"], anchor["row"], anchor["field"])
            cells[key].append(anchor)

    brief = (saved_run / "brief.txt").read_text(encoding="utf-8")
    saved_requirements = _read(saved_run, "requirements.json")
    clarifications = saved_requirements.get("clarification_answers", {})
    if clarifications:
        brief += "\nClarifications:\n" + "\n".join(f"{q} {a}" for q, a in clarifications.items())
    requirements, definition = build(brief, passages, ask)
    results = [_replay_case(case, previous.get(case["id"]),
                            answer(definition, passages, case["question"], ask),
                            passages, revised, cells, changes) for case in cases]
    return {"saved_run": str(saved_run.resolve()), "revised_documents": str(new_docs.resolve()),
            "source_changes": changes, "counts": dict(Counter(row["status"] for row in results)),
            "evidence_limit": "Exact source excerpts and identified CSV cells are compared. "
                              "Review paraphrases, conflicting updates, and changes in scope manually.",
            "requirements": requirements, "definition": definition, "cases": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("saved_run", type=Path)
    parser.add_argument("new_docs", type=Path)
    parser.add_argument("--case", help="Replay one saved case, for example q01.")
    parser.add_argument("--out", type=Path, help="Write JSON to a new file. Defaults to stdout.")
    args = parser.parse_args()
    if args.out:
        target = args.out.resolve()
        if target.exists() or any(target.is_relative_to(folder.resolve())
                                  for folder in (args.saved_run, args.new_docs)):
            parser.error("--out must be a new file outside both input folders")
    try:
        report = replay(args.saved_run, args.new_docs, Model(), args.case)
        content = json.dumps(report, ensure_ascii=False, indent=2)
        if args.out:
            with args.out.open("x", encoding="utf-8") as handle:
                print(content, file=handle)
        else:
            print(content)
    except (OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
