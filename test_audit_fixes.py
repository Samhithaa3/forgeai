import json
import tempfile
import unittest
from pathlib import Path

from evaluation import grade
from factory import answer
from forge import write_json
from serve import recover_interrupted_runs, snapshot


class AuditRegressionTests(unittest.TestCase):
    def test_answer_and_evaluator_bind_amounts_to_groups(self):
        source = "Members pay 10 dollars and visitors pay 20 dollars."
        passages = [{"id": "fees#1", "source": "fees.md", "text": source}]
        case = {"id": "q1", "category": "answerable", "expected_behavior": "answer",
                "expected_passages": ["fees#1"], "key_facts": [source]}
        for text, correct in (
            ("Visitors pay $20, while members pay $10.", True),
            ("Members pay 20 dollars and visitors pay 10 dollars.", False),
        ):
            with self.subTest(text=text):
                model_response = {"answer": text, "refused": False,
                                  "evidence": [{"id": "fees#1", "quote": source}]}
                result = answer({"retrieval": {"min_score": 0}}, passages,
                                "What do members and visitors pay?", lambda *_: json.dumps(model_response))
                self.assertEqual(result["refused"], not correct)
                grade_input = {**result, "answer": text, "refused": False, "citations": ["fees#1"]}
                self.assertEqual(grade(case, grade_input, passages)["passed"], correct)

    def test_plain_language_cost_uses_calculator_with_question_operands(self):
        question = "What is the total cost of 3 packs at $21 each?"
        def ask(system, payload):
            if "Translate the requested calculation" in system:
                return json.dumps({"expression": "3 * 21"})
            source = json.loads(payload)["sources"][0]
            self.assertEqual(source["text"], "3 * 21 = 63")
            return json.dumps({"answer": "$63", "refused": False,
                               "evidence": [{"id": source["id"], "quote": source["text"]}]})
        result = answer({"tools": ["calculator"]}, [], question, ask)
        self.assertEqual(result["answer"], "$63")
        self.assertEqual(result["tools_used"], ["calculator"])
        self.assertEqual(result["citations"], ["tool:calculator"])
        invalid = answer({"tools": ["calculator"]}, [], question,
                         lambda *_: json.dumps({"expression": "3 * 22"}))
        self.assertTrue(invalid["refused"])
        self.assertEqual(invalid["tools_used"], [])

    def test_startup_recovers_unfinished_runs_and_keeps_completed_artifacts(self):
        with tempfile.TemporaryDirectory() as sandbox:
            root = Path(sandbox)
            for i, status in enumerate(("running", None, "complete", "failed")):
                output = root / "runs" / (str(i) * 32) / "output"
                output.mkdir(parents=True)
                (output / "brief.txt").write_text("Saved brief.")
                if status:
                    write_json(output / "status.json", {"status": status, "stage": "Original stage"})
            recover_interrupted_runs(root)
            for i, status in enumerate(("failed", "failed", "complete", "failed")):
                output = root / "runs" / (str(i) * 32) / "output"
                result = snapshot(output)
                self.assertEqual(result["status"], status)
                self.assertEqual(result["stage"], "Interrupted" if i < 2 else "Original stage")
                self.assertEqual((output / "brief.txt").read_text(), "Saved brief.")
