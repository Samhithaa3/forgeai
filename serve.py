"""Local-only workbench and factory API. Run from any working directory."""
import argparse
import json
import re
import threading
import uuid
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from forge import run, ask_run, write_json

ROOT = Path(__file__).resolve().parent
SLOTS = threading.BoundedSemaphore(1)
DEMO = {"equipment","parts"}


def folder_for(key):
    if key.startswith("demo-") and key[5:] in DEMO:
        return ROOT / "demos" / key[5:] / "run"
    if re.fullmatch("[a-f0-9]{32}",key):
        return ROOT / "runs" / key / "output"
    raise ValueError("Invalid run ID")


def snapshot(folder):
    if not folder.is_dir():
        raise FileNotFoundError("Unknown run")
    status = folder / "status.json"
    state = json.loads(status.read_text()) if status.exists() else {"status":"queued","stage":"Starting"}
    files = {"requirements":"requirements.json","definition":"definition.json","scorecards":"scorecards.json","report":"report.md"}
    if state["status"]=="running" and (folder/"model-calls.jsonl").is_file():
        completed = len((folder/"model-calls.jsonl").read_text().splitlines())
        state["stage"] += f" · {completed} model calls completed"
    progress = folder / "evaluation-progress.json"
    if state["status"]=="running" and progress.is_file():
        current=json.loads(progress.read_text())
        state["stage"] += f" · iteration {current['iteration']}, {current['completed']}/{current['total']} cases"
    state["artifacts"] = {}
    for key,name in files.items():
        path = folder / name
        if path.is_file() and (state["status"] == "complete" or key=="requirements"):
            state["artifacts"][key] = path.read_text() if key=="report" else json.loads(path.read_text())
    return state


def recover_interrupted_runs(root):
    for folder in (root / "runs").glob("*/output"):
        if not re.fullmatch("[a-f0-9]{32}", folder.parent.name):
            continue
        path = folder / "status.json"
        try:
            status = json.loads(path.read_text()).get("status")
        except (OSError, ValueError, AttributeError):
            status = None
        if status not in {"complete", "failed"}:
            write_json(path, {"status": "failed", "stage": "Interrupted",
                              "error": "The local server restarted before this build finished. Start a new build."})


class Handler(SimpleHTTPRequestHandler):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,directory=str(ROOT / "dist"),**kwargs)

    def respond(self,status,data):
        raw=json.dumps(data,ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type","application/json; charset=utf-8")
        self.send_header("Cache-Control","no-store")
        self.send_header("Content-Length",str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.headers.get("Host","") not in {f"localhost:{self.server.server_port}", f"127.0.0.1:{self.server.server_port}"}:
            return self.respond(403,{"error":"Local requests only"})
        route=urlsplit(self.path).path
        if not route.startswith("/api/"):
            return super().do_GET()
        try:
            if route.startswith("/api/demos/") and route[11:] in DEMO:
                base=ROOT/"demos"/route[11:]
                documents=[{"name":p.name,"text":p.read_text()} for p in sorted((base/"docs").iterdir()) if p.suffix.lower() in {".txt",".csv",".md"}]
                return self.respond(200,{"brief":(base/"brief.txt").read_text(),"documents":documents})
            evidence = re.fullmatch(r"/api/runs/([^/]+)/passages",route)
            if evidence:
                return self.respond(200,json.loads((folder_for(evidence[1])/"passages.json").read_text()))
            if route.startswith("/api/runs/"):
                return self.respond(200,snapshot(folder_for(route[10:])))
            self.respond(404,{"error":"Unknown endpoint"})
        except (ValueError,OSError) as exc:
            self.respond(404,{"error":str(exc)})

    def do_POST(self):
        host=self.headers.get("Host","")
        allowed={f"localhost:{self.server.server_port}",f"127.0.0.1:{self.server.server_port}"}
        origin=self.headers.get("Origin")
        if host not in allowed or (origin and origin!="http://"+host):
            return self.respond(403,{"error":"Local requests only"})
        try:
            n=int(self.headers.get("Content-Length",0))
            if self.headers.get_content_type()!="application/json" or not 0<n<=2_000_000:
                raise ValueError("Expected JSON under 2 MB")
            data=json.loads(self.rfile.read(n))
            if not isinstance(data,dict): raise ValueError("Expected a JSON object")
            if self.path=="/api/build":
                brief=data.get("brief")
                docs=data.get("documents")
                if not isinstance(brief,str) or not 0<len(brief.strip())<=12000 or not isinstance(docs,list) or not 1<=len(docs)<=30:
                    raise ValueError("Provide a brief and 1–30 documents")
                seen=set()
                for d in docs:
                    if not isinstance(d,dict): raise ValueError("Invalid document")
                    name=d.get("name","")
                    if not isinstance(name,str) or not re.fullmatch(r"[\w .()-]{1,140}\.(txt|md|csv)",name,re.I) or name.casefold() in seen:
                        raise ValueError("Use unique text, Markdown or CSV filenames")
                    if not isinstance(d.get("text"),str) or not d["text"].strip(): raise ValueError("Empty document")
                    seen.add(name.casefold())
                if not SLOTS.acquire(blocking=False): return self.respond(409,{"error":"Another factory run is active"})
                key=uuid.uuid4().hex
                out=folder_for(key)
                def job():
                    try:
                        src=out.parent/"docs"; src.mkdir()
                        for d in docs:(src/d["name"]).write_text(d["text"],encoding="utf-8")
                        run(brief,src,out)
                    except Exception as exc:
                        write_json(out/"status.json",{"status":"failed","stage":"Interrupted","error":str(exc)})
                    finally:SLOTS.release()
                try:
                    out.mkdir(parents=True)
                    threading.Thread(target=job,daemon=True).start()
                except Exception:
                    SLOTS.release()
                    raise
                return self.respond(202,{"id":key})
            m=re.fullmatch(r"/api/runs/([^/]+)/chat",self.path)
            if m:
                folder=folder_for(m[1])
                if snapshot(folder)["status"]!="complete":return self.respond(409,{"error":"Agent is still building"})
                q=data.get("question")
                if not isinstance(q,str) or not 0<len(q.strip())<=4000:raise ValueError("Enter a question up to 4000 characters")
                return self.respond(200,ask_run(folder,q))
            self.respond(404,{"error":"Unknown endpoint"})
        except (ValueError,FileNotFoundError) as exc:self.respond(400,{"error":str(exc)})
        except (OSError,RuntimeError) as exc:self.respond(503,{"error":str(exc)})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--port",type=int,default=8974)
    port=cli.parse_args().port
    with ThreadingHTTPServer(("127.0.0.1",port),Handler) as server:
        recover_interrupted_runs(ROOT)
        print(f"http://127.0.0.1:{port}/factory.html",flush=True)
        server.serve_forever()
