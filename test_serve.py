from contextlib import ExitStack
import http.client
import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import serve
from factory import ingest
from forge import write_json


class QuietHandler(serve.Handler):
    def log_message(self, format, *args):
        pass


class ApiTests(unittest.TestCase):
    def setUp(self):
        try:
            server = serve.ThreadingHTTPServer(("127.0.0.1", 0), QuietHandler)
        except PermissionError as exc:
            self.skipTest(f"Loopback sockets unavailable: {exc}")
        self.addCleanup(server.server_close)
        listener = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        listener.start()
        self.addCleanup(listener.join)
        self.addCleanup(server.shutdown)
        self.port = server.server_port
        resources = ExitStack()
        self.addCleanup(resources.close)
        self.root = Path(resources.enter_context(tempfile.TemporaryDirectory()))
        resources.enter_context(patch.object(serve, "ROOT", self.root))
        resources.enter_context(patch.object(serve, "SLOTS", threading.BoundedSemaphore(1)))
        self.build_input = {"brief": "Explain observatory tours.",
                            "documents": [{"name": "visits.md", "text": "Tours start at sunset."}]}

    def request(self, path, payload=None, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=3)
        try:
            headers = dict(headers or {})
            if payload is not None:
                headers["Content-Type"] = "application/json"
            conn.request("POST" if payload is not None else "GET", path,
                         body=json.dumps(payload) if payload is not None else None, headers=headers)
            response = conn.getresponse()
            self.assertEqual(response.getheader("Cache-Control"), "no-store")
            return response.status, json.loads(response.read())
        finally:
            conn.close()

    def test_rejects_cross_origin_and_invalid_sources(self):
        with patch.object(serve, "run") as run:
            for headers in ({"Origin": "https://other.example"}, {"Origin": "null"},
                            {"Host": f"forge.example:{self.port}"}):
                with self.subTest(headers=headers):
                    status, _ = self.request("/api/build", self.build_input, headers)
                    self.assertEqual(status, 403)

            for invalid_documents in (
                    [{"name": "../visits.md", "text": "A note"}],
                    [{"name": "visits.md", "text": ""}],
                    [{"name": "visits.md", "text": "A note"}, {"name": "VISITS.MD", "text": "Duplicate"}]):
                with self.subTest(documents=invalid_documents):
                    invalid = {**self.build_input, "documents": invalid_documents}
                    self.assertEqual(self.request("/api/build", invalid)[0], 400)
            run.assert_not_called()
        self.assertEqual(self.request("/api/runs/not-a-run")[0], 404)

    def test_same_origin_run_status_artifacts_evidence_and_chat(self):
        job_started = threading.Event()
        release_job = threading.Event()
        job_finished = threading.Event()

        def run_stub(brief, docs, out):
            try:
                write_json(out / "passages.json", ingest(docs))
                write_json(out / "requirements.json", {"objective": brief})
                write_json(out / "status.json", {"status": "running", "stage": "Evaluating"})
                job_started.set()
                if not release_job.wait(3):
                    raise RuntimeError("Timed out waiting to finish the test run")
                write_json(out / "definition.json", {"name": "Observatory desk"})
                write_json(out / "scorecards.json", {"iterations": []})
                (out / "report.md").write_text("Evaluation finished.", encoding="utf-8")
                write_json(out / "status.json", {"status": "complete", "stage": "Report ready"})
            finally:
                job_finished.set()

        answer = {"answer": "Tours start at sunset.", "refused": False,
                  "citations": ["visits.md#1"], "retrieved": ["visits.md#1"], "tools_used": []}
        origin = {"Origin": f"http://127.0.0.1:{self.port}"}
        with patch.object(serve, "run", side_effect=run_stub), patch.object(serve, "ask_run", return_value=answer) as ask:
            try:
                status, body = self.request("/api/build", self.build_input, origin)
                self.assertEqual(status, 202)
                self.assertTrue(job_started.wait(3))
                route = f"/api/runs/{body['id']}"
                status, run = self.request(route)
                self.assertEqual(status, 200)
                self.assertEqual(run["status"], "running")
                self.assertEqual(run["artifacts"]["requirements"]["objective"], self.build_input["brief"])
                self.assertEqual(self.request("/api/build", self.build_input, origin)[0], 409)
                self.assertEqual(self.request(f"{route}/chat", {"question": "When?"}, origin)[0], 409)
                ask.assert_not_called()
            finally:
                release_job.set()
                job_finished.wait(3)

            status, run = self.request(route)
            self.assertEqual(status, 200)
            self.assertEqual(run["status"], "complete")
            self.assertEqual(run["artifacts"]["definition"]["name"], "Observatory desk")
            self.assertEqual(run["artifacts"]["report"], "Evaluation finished.")
            status, passages = self.request(f"{route}/passages")
            self.assertEqual(status, 200)
            self.assertEqual(passages[0]["text"], "Tours start at sunset.")
            self.assertEqual(passages[0]["id"], answer["citations"][0])
            self.assertEqual(self.request(f"{route}/chat", {"question": "  "}, origin)[0], 400)
            self.assertEqual(self.request(f"{route}/chat", {"question": "When?"}, origin), (200, answer))
            ask.assert_called_once_with(self.root / "runs" / body["id"] / "output", "When?")


if __name__ == "__main__":
    unittest.main()
