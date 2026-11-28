"""ForgeAI local factory and generic agent runner."""
import argparse
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

from factory import answer, build, ingest


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


class Model:
    def __init__(self, log=None):
        self.endpoint = os.environ.get("FORGE_MODEL_URL", "http://127.0.0.1:8973/v1").rstrip("/")
        self.name = os.environ.get("FORGE_MODEL", "forge-qwen")
        self.log = log
        self.calls = 0
        self.cache = {}

    def __call__(self, system, user):
        key = (system,user)
        if key in self.cache:
            return self.cache[key]
        payload = {"model": self.name, "temperature": 0, "seed": 42,
                   "max_tokens": 900, "messages": [{"role": "system", "content": system},
                                                    {"role": "user", "content": user}]}
        if "json" in system.lower():
            payload["response_format"] = {"type":"json_object"}
        headers = {"Content-Type": "application/json"}
        if os.environ.get("FORGE_API_KEY"):
            headers["Authorization"] = "Bearer " + os.environ["FORGE_API_KEY"]
        started = time.monotonic()
        recovery = None
        for attempt in range(2):
            req = urllib.request.Request(self.endpoint + "/chat/completions",
                                         json.dumps(payload).encode(), headers)
            try:
                with urllib.request.urlopen(req, timeout=360) as response:
                    result = json.load(response)
                break
            except urllib.error.HTTPError as exc:
                detail = exc.read(600).decode(errors="replace")
                if attempt == 0 and exc.code == 400 and "nested more than" in detail and "response_format" in payload:
                    # llama.cpp can reject its own deeply nested generated JSON.
                    recovery = "Retried after decoder nesting limit"
                    del payload["response_format"]
                    payload["max_tokens"] = 400
                    continue
                raise RuntimeError(f"Model returned HTTP {exc.code}: {detail}") from exc
            except (OSError, ValueError) as exc:
                raise RuntimeError(f"Model endpoint unavailable at {self.endpoint}. {exc}") from exc
        try:
            reply = result["choices"][0]["message"]["content"]
        except (KeyError,IndexError,TypeError) as exc:
            raise RuntimeError("Model response lacks a completion message") from exc
        if not isinstance(reply, str) or not reply.strip():
            raise RuntimeError("Model returned empty content")
        self.calls += 1
        if self.log:
            with self.log.open("a", encoding="utf-8") as f:
                print(json.dumps({"call": self.calls, "model": result.get("model", self.name),
                                  "seconds": round(time.monotonic()-started, 2), "usage": result.get("usage"),
                                  "recovery": recovery, "finish_reason":result["choices"][0].get("finish_reason")}), file=f)
        self.cache[key] = reply
        return reply


def evaluate_run(brief, passages, requirements, definition, ask, out, stage):
    stage("Generating cases, evaluating answers and repairing failures")
    from evaluation import evaluate_factory
    chosen = evaluate_factory(brief,requirements,definition,passages,ask,answer,out)
    write_json(out / "definition.json", chosen)
    stage("Checking unused evidence with the selected definition")
    from blind import blind_check, write_blind
    cases = json.loads((out / "evals.json").read_text())
    write_blind(out, blind_check(brief, passages, chosen, cases, ask, answer))
    write_json(out / "status.json", {"status":"complete","stage":"Report ready","model":ask.name,"calls":ask.calls})


def run(brief, docs, out, interactive=False, notify=print):
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError(f"Choose an empty output directory: {out}")
    ask = Model(out / "model-calls.jsonl")
    def stage(name):
        write_json(out / "status.json", {"status":"running","stage":name})
        notify(name)
    try:
        stage("Reading source documents")
        passages = ingest(docs)
        if not passages or not brief.strip():
            raise ValueError("Supply a nonempty brief and readable documents")
        (out / "brief.txt").write_text(brief, encoding="utf-8")
        write_json(out / "passages.json", passages)
        stage("Checking requirements and generating the agent")
        requirements, definition = build(brief, passages, ask, interactive=interactive)
        write_json(out / "requirements.json", requirements)
        write_json(out / "definition.initial.json", definition)
        evaluate_run(brief, passages, requirements, definition, ask, out, stage)
        notify(f"Report ready in {out}")
    except Exception as exc:
        write_json(out / "status.json", {"status":"failed","stage":"Interrupted","error":str(exc)})
        raise


def ask_run(folder, question):
    read = lambda name: json.loads((folder/name).read_text(encoding="utf-8"))
    return answer(read("definition.json"), read("passages.json"), question, Model())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("build")
    for name in ("brief", "docs", "out"):
        create.add_argument("--"+name, required=True, type=Path)
    create.add_argument("--interactive", action="store_true")
    chat = commands.add_parser("chat")
    chat.add_argument("folder", type=Path)
    chat.add_argument("question", nargs="?")
    args = parser.parse_args()
    if args.command == "build":
        run(args.brief.read_text(encoding="utf-8"),args.docs,args.out,args.interactive)
    elif args.question:
        print(json.dumps(ask_run(args.folder,args.question),indent=2,ensure_ascii=False))
    else:
        while True:
            try:
                q = input("Question (empty to quit): ").strip()
            except EOFError:
                break
            if not q: break
            print(json.dumps(ask_run(args.folder,q), indent=2, ensure_ascii=False))
