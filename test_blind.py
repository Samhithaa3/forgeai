import unittest

from blind import blind_check


class BlindTests(unittest.TestCase):
    def test_excludes_used_and_near_duplicate_evidence(self):
        facts = ["Reservations expire after 30 minutes.",
                 "Reservations always expire after 30 minutes.",
                 "Only staff may authorize curbside pickup.",
                 "The desk closes at 16:00 on Fridays.",
                 "Battery packs cannot be opened.",
                 "Lost accessories incur a separate replacement charge."]
        passages = [{"id": f"p{i}", "source": "policy.md", "text": fact}
                    for i, fact in enumerate(facts)]
        used = [{"key_facts": facts[:1], "question": "When do reservations expire?"}]

        def answer(definition, corpus, question, ask):
            self.assertIs(definition, selected)
            anchor = next(p for p in corpus if p["text"].split()[0] in question)
            return {"answer": anchor["text"], "citations": [anchor["id"]],
                    "retrieved": [anchor["id"]], "refused": False}

        selected = {"name": "release"}
        result = blind_check("brief", passages, selected, used, lambda *_: "{}", answer)
        self.assertEqual(result["total"], 4)
        self.assertEqual(result["passed"], 4)
        self.assertEqual({case["key_facts"][0] for case in result["cases"]}, set(facts[2:]))

    def test_skips_exhausted_corpus_without_model_calls(self):
        fact = "Reservations expire after 30 minutes."
        passages = [{"id": "p1", "source": "policy.md", "text": fact}]
        dev = [{"key_facts": [fact], "question": "When do reservations expire?"}]
        result = blind_check("brief", passages, {}, dev, None, None)
        self.assertEqual(result["status"], "skipped")
        self.assertEqual(result["total"], 0)


if __name__ == "__main__":
    unittest.main()
