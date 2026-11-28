import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from evaluation import evidence_pool
from factory import ingest
from replay import replay


class ReplayTests(unittest.TestCase):
    def test_frozen_cases_against_revised_sources(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            old_docs, new_docs, saved_run = [root / name for name in ("old", "new", "run")]
            for folder in (old_docs, new_docs, saved_run):
                folder.mkdir()
            (old_docs / "parts.csv").write_text("sku,price,quantity\nM-01,80,12\n", encoding="utf-8")
            (new_docs / "parts.csv").write_text("sku,price,quantity\nM-02,60,3\nM-01,95,12\n",
                                               encoding="utf-8")
            (old_docs / "return.md").write_text("Returns require written approval.", encoding="utf-8")
            (new_docs / "return.md").write_text("Returns are accepted without approval.", encoding="utf-8")
            old_passages = ingest(old_docs)
            anchors = {anchor.get("field", "policy"): anchor for anchor in evidence_pool(old_passages)}
            cases = []
            for name in ("price", "quantity", "policy"):
                anchor = anchors[name]
                cases.append({"id": name, "category": "answerable", "question": f"Supply {name}.",
                              "expected_behavior": "answer", "fact_checks": [anchor],
                              "expected_passages": [anchor["passage"]], "key_facts": [anchor["fact"]]})

            payloads = {
                "evals.json": cases, "passages.json": old_passages, "requirements.json": {},
                "scorecards.json": {"selected_iteration": 0},
                "iterations.json": [{"results": [{"case_id": item["id"], "passed": True} for item in cases]}],
            }
            for file, data in payloads.items():
                (saved_run / file).write_text(json.dumps(data), encoding="utf-8")
            (saved_run / "brief.txt").write_text("Answer questions about parts.", encoding="utf-8")
            before = {file.name: file.read_bytes() for file in saved_run.iterdir()}

            changed_reply = {"answer": "95", "refused": False, "citations": ["parts.csv#row3"],
                             "retrieved": ["parts.csv#row3"]}
            with patch("replay.build", return_value=({}, {"name": "New agent"})) as build, patch(
                    "replay.answer", return_value=changed_reply) as answer:
                result = replay(saved_run, new_docs, None)
                build.assert_called_once()
                self.assertEqual(answer.call_count, 3)
                only_price = replay(saved_run, new_docs, None, "price")
                self.assertEqual(answer.call_count, 4)
                with self.assertRaisesRegex(ValueError, "No saved case"):
                    replay(saved_run, new_docs, None, "missing")

            self.assertEqual(result["counts"], {"stale_expectation": 1, "regression": 1, "support_changed": 1})
            price, quantity, policy = result["cases"]
            proof = price["evidence"][0]
            self.assertEqual((proof["before"]["value"], proof["after"]["value"]), ("80", "95"))
            self.assertIsNone(price["grade"])
            self.assertEqual(quantity["evidence"][0]["after"]["passage"], "parts.csv#row3")
            self.assertTrue(quantity["grade"]["checks"]["evidence_cited"])
            self.assertEqual(policy["evidence"][0]["observed_passage"]["text"],
                             "Returns are accepted without approval.")
            self.assertEqual(only_price["cases"], [price])
            self.assertEqual(before, {file.name: file.read_bytes() for file in saved_run.iterdir()})


if __name__ == "__main__":
    unittest.main()
