import json
from pathlib import Path
import tempfile
import unittest

from evaluation import CASE_COUNTS, evaluate_factory, generate_cases, grade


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
        for category, count in CASE_COUNTS.items():
            self.assertEqual(sum(case["category"] == category for case in cases), count)
        for case in cases:
            if case["category"] == "multi_doc":
                self.assertEqual(set(case["expected_sources"]), {"fees.md", "policy.md"})
                self.assertEqual(len(case["key_facts"]), 2)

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

    def test_evaluation_records_repairs_and_chooses_best_observed_iteration(self):
        definition = {"system_prompt": "Answer the question.", "retrieval": {"top_k": 2, "min_score": 0.22}}

        def answer(candidate, passages, question, ask):
            if " supplement ZZ-" in question:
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
