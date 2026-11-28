import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from evaluation import evaluate_factory, generate_cases, grade, score_candidates


PASSAGES = [
    {"id": "p1", "source": "policy.md", "text": "Standard reservations expire after 30 minutes."},
    {"id": "p2", "source": "fees.md", "text": "Replacement fees start at $20 per kit."},
]
RESPONSE = {"answer": "Standard reservations expire after 30 minutes.", "citations": ["p1"],
            "retrieved": ["p1"], "refused": False, "tools_used": []}


class EvaluationTests(unittest.TestCase):
    def test_generation_anchors_categories_and_logs_fallback(self):
        calls = []

        def ask(system, user):
            batch = json.loads(user)["cases"]
            calls.append(batch)
            return json.dumps({"q01": "When do standard reservations expire?"})

        cases, generation = generate_cases("Create a document assistant.", PASSAGES, ask)
        self.assertEqual(len(calls), 5)
        self.assertEqual(len(generation), 5)
        self.assertEqual(len({case["question"] for case in cases}), 20)
        self.assertEqual(cases[0]["question_origin"], "model")
        self.assertEqual(cases[1]["question_origin"], "evidence template")
        self.assertEqual(sum(case["category"] == "answerable" for case in cases), 12)
        self.assertEqual(sum(case["category"] == "ambiguous" for case in cases), 0)
        self.assertEqual(sum(case["category"] == "must_refuse" for case in cases), 4)
        self.assertEqual(sum(case["category"] == "multi_doc" for case in cases), 4)
        for case in cases:
            if case["category"] == "multi_doc":
                self.assertEqual(set(case["expected_sources"]), {"fees.md", "policy.md"})
                self.assertEqual(len(case["key_facts"]), 2)

    def test_demo_generation_keeps_grounded_ambiguity_and_diversity(self):
        from factory import ingest

        for demo in ("equipment", "parts"):
            with self.subTest(demo=demo):
                docs = Path(__file__).parent / "demos" / demo / "docs"
                corpus = ingest(docs)
                cases, _ = generate_cases("brief", corpus, lambda *_: json.dumps({
                    f"q{n:02}": "What is the description of the Food-line gasket?"
                    for n in range(13, 17)
                }))
                factual = [case for case in cases if case["id"] <= "q08"]
                self.assertGreaterEqual(len({source for case in factual for source in case["expected_sources"]}), 3)
                fields = {a["field"] for case in factual for a in case["fact_checks"] if "field" in a}
                self.assertGreaterEqual(len(fields), 2)
                ambiguous = [case for case in cases if case["category"] == "ambiguous"]
                self.assertEqual(len(ambiguous), 4)
                for case in ambiguous:
                    left, right = case["ambiguity_evidence"]["alternatives"]
                    self.assertNotEqual(left["row"], right["row"])
                    self.assertNotEqual(left["value"], right["value"])
                    self.assertEqual(left["field"], right["field"])
                    self.assertNotIn(left["row"], case["question"])
                    self.assertNotIn(right["row"], case["question"])

    def test_grade_detects_distinct_failure_modes(self):
        cases, _ = generate_cases("brief", PASSAGES, lambda *_: "")
        case = cases[0]
        self.assertTrue(grade(case, RESPONSE, PASSAGES)["passed"])
        scenarios = [
            ({"citations": [], "retrieved": []}, "retrieval miss"),
            ({"refused": True, "citations": []}, "wrong refusal"),
            ({"answer": "Standard reservations expire after 90 minutes."}, "hallucination"),
            ({"answer": "Thirty minutes."}, "prompt defect"),
            ({"citations": ["imaginary"]}, "hallucination"),
        ]
        for overrides, expected in scenarios:
            with self.subTest(expected=expected, overrides=overrides):
                self.assertEqual(grade(case, {**RESPONSE, **overrides}, PASSAGES)["failure"], expected)

    def test_grade_rejects_negation_and_extraneous_claim(self):
        cases, _ = generate_cases("brief", PASSAGES, lambda *_: "")
        case = cases[0]
        reversed_fact = {**RESPONSE, "answer": "Standard reservations do not expire after 30 minutes."}
        self.assertEqual(grade(case, reversed_fact, PASSAGES)["failure"], "hallucination")
        added_claim = {**RESPONSE, "answer": RESPONSE["answer"] + " Staff provide unlimited refunds."}
        self.assertEqual(grade(case, added_claim, PASSAGES)["failure"], "hallucination")

    def test_csv_eval_checks_one_named_cell(self):
        passages = [{"id": "stock.csv#row2", "source": "stock.csv", "kind": "csv",
                     "text": "sku: BR-6204; available: 20; allocated: 8"}]
        cases, _ = generate_cases("brief", passages, lambda *_: "")
        case = cases[0]
        self.assertEqual(len(case["key_facts"]), 1)
        self.assertIn("BR-6204", case["question"])
        self.assertNotIn("allocated", case["question"])
        result = {**RESPONSE, "answer": "20", "citations": ["stock.csv#row2"],
                  "retrieved": ["stock.csv#row2"]}
        self.assertTrue(grade(case, result, passages)["passed"])

    def test_resuming_preserves_checkpoints_and_tests_indexed_evidence_once(self):
        cases, _ = generate_cases("brief", PASSAGES, lambda *_: "")
        cases = cases[:1]
        seen = []

        def answer(candidate, passages, question, ask):
            seen.append(candidate.get("answer_mode"))
            if candidate.get("answer_mode") == "indexed_evidence":
                return RESPONSE
            return {**RESPONSE, "answer": "I cannot answer.", "refused": True, "citations": []}

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            definition = {"system_prompt": "Answer the question."}
            with patch("evaluation.MAX_ITERATIONS", 2):
                score_candidates(definition, PASSAGES, cases, None, answer, path)
            checkpoint = json.loads((path / "iterations.json").read_text())
            selected = score_candidates(definition, PASSAGES, cases, None, answer, path, checkpoint)
            rows = json.loads((path / "iterations.json").read_text())
            self.assertEqual(seen, [None, None, "indexed_evidence"])
            self.assertEqual(rows[:2], checkpoint)
            self.assertEqual(len(rows), 3)
            self.assertEqual(rows[2]["scorecard"]["fixed"], [cases[0]["id"]])
            self.assertEqual(rows[2]["changes"][0]["addresses"], ["wrong refusal"])
            self.assertEqual(selected["answer_mode"], "indexed_evidence")

    def test_evaluation_records_repairs_and_chooses_best_observed_iteration(self):
        definition = {"system_prompt": "Answer the question.", "retrieval": {"top_k": 2, "min_score": 0.22}}

        def answer(candidate, passages, question, ask):
            if question.startswith(("Can you tell", "What date and time", "Who personally", "What payment")):
                return {**RESPONSE, "answer": "The record is missing.", "citations": [], "refused": True}
            if candidate["retrieval"]["top_k"] > 2:
                return {**RESPONSE, "answer": "Standard reservations expire after 30 minutes. "
                        "Replacement fees start at $20 per kit.",
                        "citations": ["p1", "p2"], "retrieved": ["p1", "p2"]}
            return {**RESPONSE, "citations": [], "retrieved": [], "refused": True}

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            selected = evaluate_factory("brief", {}, definition, PASSAGES, lambda *_: "", answer, path)
            iterations = json.loads((path / "iterations.json").read_text())
            scorecards = json.loads((path / "scorecards.json").read_text())
            self.assertLessEqual(len(iterations), 3)
            self.assertGreaterEqual(len(iterations), 2)
            self.assertEqual(iterations[0]["definition"], definition)
            self.assertEqual(selected, iterations[scorecards["selected_iteration"]]["definition"])
            self.assertEqual(scorecards["iterations"][-1]["total"], 20)
            self.assertTrue((path / "residual_failures.json").exists())
            self.assertTrue((path / "report.md").exists())


if __name__ == "__main__":
    unittest.main()
