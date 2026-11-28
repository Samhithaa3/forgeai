import json
from io import BytesIO
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from factory import REFUSAL, answer, build, ingest
from forge import Model, ask_run, write_json


SOURCE = {"id": "garden.txt#1", "source": "garden.txt",
          "text": "Greenhouse visits require a volunteer escort."}


def grounded_reply(payload):
    source = payload["sources"][0]
    return json.dumps({"answer": source["text"], "refused": False,
                       "evidence": [{"id": source["id"], "quote": source["text"]}]})


class FactoryTests(unittest.TestCase):
    def test_malformed_intake_and_unsupported_requirements(self):
        brief = "Explain greenhouse visits. Issue parking permits."
        replies = [
            "malformed intake",
            '{"status":"supported","source_indices":[1]}',
            "malformed definition",
        ]
        requirements, definition = build(brief, [SOURCE], Mock(side_effect=replies))
        self.assertEqual([item["status"] for item in requirements["capabilities"]],
                         ["supported", "unsupported"])
        self.assertEqual(requirements["scope"], ["Explain greenhouse visits."])
        self.assertIn("Unsupported portions of Issue parking permits.", definition["must_refuse"])
        self.assertTrue(definition["system_prompt"])

        unused_model = Mock()
        result = answer(definition, [SOURCE], "Issue parking permits.", unused_model)
        unused_model.assert_not_called()
        self.assertEqual(result["answer"], REFUSAL)
        self.assertEqual(result["citations"], [])

    def test_intake_preserves_omitted_topics_and_rejects_placeholders(self):
        brief = ("Answer questions about greenhouse visits, return deadlines, and permits. "
                 "Flag unsupported requests such as tool rentals.")
        proposal = {"agent_name": "short name", "audience": "intended users", "tone": "response style",
                    "capabilities": [{"name": "greenhouse visits", "description": "concrete question types requested"}]}
        ask = Mock(side_effect=[json.dumps(proposal), '{"status":"supported","source_indices":[1]}', "{}"])
        requirements, _ = build(brief, [SOURCE], ask)
        checks = {item["name"]: item for item in requirements["capabilities"]}
        self.assertEqual(requirements["agent_name"], "Document Assistant")
        self.assertEqual(requirements["audience"], "Audience not specified")
        self.assertEqual(checks["greenhouse visits"]["description"], "greenhouse visits")
        self.assertEqual(checks["return deadlines"]["status"], "unsupported")
        self.assertEqual(checks["permits"]["status"], "unsupported")
        self.assertEqual(checks["tool rentals"]["status"], "unsupported")
        self.assertIn("tool rentals", requirements["must_refuse"])
        self.assertTrue(checks["greenhouse visits"]["evidence_quotes"])
        self.assertNotIn("evidence_quotes", ask.call_args.args[1])

    def test_grounding_rejects_malformed_or_unverified_answers(self):
        definition = {"tools": [], "must_refuse": ["Parking permits"]}
        bad_evidence = [
            "no structured answer",
            '{"answer":"Escort required.","refused":false,"evidence":"garden.txt#1"}',
            '{"answer":"Escort required.","refused":false,"evidence":[{"id":"ghost","quote":"volunteer escort"}]}',
            '{"answer":"Nine escorts required.","refused":false,"evidence":[{"id":"garden.txt#1","quote":"Nine escorts"}]}',
            '{"answer":"9 escorts required.","refused":false,"evidence":[{"id":"garden.txt#1","quote":"volunteer escort"}]}',
            '{"answer":"Parking permits are approved.","refused":false,"evidence":[{"id":"garden.txt#1","quote":"volunteer escort"}]}',
        ]
        for response in bad_evidence:
            with self.subTest(response=response):
                stub = Mock(return_value=response)
                result = answer(definition, [SOURCE], "Explain greenhouse visits.", stub)
                self.assertTrue(result["refused"])
                self.assertEqual(result["citations"], [])
                self.assertEqual(json.loads(stub.call_args.args[1])["refusal_boundaries"], ["Parking permits"])

    def test_indexed_answer_checks_numbered_sources_and_keeps_original_citation(self):
        passage = {**SOURCE, "text": "Greenhouse tours begin at 10. Greenhouse tours last 45 minutes."}
        definition = {"answer_mode": "indexed_evidence"}
        question = "How long do greenhouse tours last?"

        def choose(system, payload):
            self.assertIn("numbered source excerpts", system)
            options = json.loads(payload)["sources"]
            self.assertEqual(options, [
                {"index": 1, "source": "garden.txt", "text": "Greenhouse tours begin at 10."},
                {"index": 2, "source": "garden.txt", "text": "Greenhouse tours last 45 minutes."},
            ])
            return '{"action":"answer","answer":"45 minutes","evidence":[2]}'

        model = Mock(side_effect=choose)
        result = answer(definition, [passage], question, model)
        model.assert_called_once()
        self.assertEqual(result["answer"], "45 minutes")
        self.assertEqual(result["citations"], ["garden.txt#1"])

        for picks in ([1], [3], [True], ["2"], [2, 3]):
            with self.subTest(picks=picks):
                malformed = json.dumps({"action": "answer", "answer": "45 minutes", "evidence": picks})
                self.assertTrue(answer(definition, [passage], question, Mock(return_value=malformed))["refused"])
        clarify = Mock(return_value='{"action":"clarify","answer":"Which tour do you mean?","evidence":[]}')
        result = answer(definition, [passage], "When does it start?", clarify)
        self.assertEqual(result["answer"], "Which tour do you mean?")
        self.assertEqual(result["citations"], [])

    def test_only_declared_tools_run(self):
        brief = "Calculate arithmetic and look up inventory. Never use weather."
        row = {"id": "plants.csv#row2", "source": "plants.csv", "kind": "csv",
               "text": "sku: H-11; stock: 7"}
        requirements, definition = build(
            brief, [row], Mock(return_value='{"tools":["weather","unknown"],"capabilities":[]}'))
        self.assertEqual(set(requirements["tools"]), {"calculator", "csv_lookup"})
        self.assertEqual(set(definition["tools"]), {"calculator", "csv_lookup"})
        question = "Calculate -4 + 9"
        stub = Mock(side_effect=lambda system, payload: grounded_reply(json.loads(payload)))
        result = answer(definition, [], question, stub)
        self.assertEqual(result["tools_used"], ["calculator"])
        self.assertEqual(result["citations"], ["tool:calculator"])
        self.assertEqual(result["answer"], "-4 + 9 = 5")
        with patch("factory._weather") as weather:
            result = answer(definition, [], "What is the weather at 54, -1?", stub)
            weather.assert_not_called()
        self.assertTrue(result["refused"])
        self.assertEqual(result["tools_used"], [])

    def test_malformed_model_transport_raises_runtime_error(self):
        for body in (b"{}", b'{"choices":[]}', b'{"choices":[{"message":{"content":null}}]}'):
            with self.subTest(body=body), patch("forge.urllib.request.urlopen", return_value=BytesIO(body)):
                with self.assertRaisesRegex(RuntimeError, "Model response|Model returned"):
                    Model()("Return JSON.", "Test request")

    def test_runner_uses_saved_definition_and_source_snapshots(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            docs = root / "files"
            docs.mkdir()
            source = docs / "observatory.md"
            definition = {"tools": [], "system_prompt": "Observatory guide"}
            question = "When are observatory tours?"
            for name, day in (("first", "Tuesday"), ("revised", "Thursday")):
                source.write_text(f"Observatory tours are on {day}.", encoding="utf-8")
                out = root / name
                out.mkdir()
                write_json(out / "definition.json", definition)
                write_json(out / "passages.json", ingest(docs))

            def respond(system, payload):
                return grounded_reply(json.loads(payload))

            with patch("forge.Model", return_value=respond):
                first = ask_run(root / "first", question)
                revised = ask_run(root / "revised", question)
            self.assertEqual(first["answer"], "Observatory tours are on Tuesday.")
            self.assertEqual(revised["answer"], "Observatory tours are on Thursday.")
            self.assertEqual(revised["citations"], ["observatory.md#1"])


if __name__ == "__main__":
    unittest.main()
