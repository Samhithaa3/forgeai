"""Extend a completed ForgeAI checkpoint using its original evaluation cases."""

import argparse
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from blind import blind_check, write_blind
from evaluation import MAX_ITERATIONS, score_candidates
from factory import answer
from forge import Model, write_json


def extend(folder):
    def read(name):
        return json.loads((folder / name).read_text(encoding="utf-8"))

    status = read("status.json")
    if status["status"] != "complete":
        raise ValueError("Supply a completed ForgeAI run folder.")
    checkpoints = read("iterations.json")
    if not checkpoints or len(checkpoints) >= MAX_ITERATIONS:
        raise ValueError("The run must have at least one checkpoint and room for another scored version.")
    prior_selection = read("scorecards.json")["selected_iteration"]
    prior_definition = read("definition.json")
    if prior_definition != checkpoints[prior_selection]["definition"]:
        raise ValueError("The release definition does not match the selected checkpoint.")
    cases = read("evals.json")
    passages = read("passages.json")
    log = folder / "extension-model-calls.jsonl"
    ask = Model(log)
    with TemporaryDirectory(dir=folder) as staging:
        staged = Path(staging)
        selected = score_candidates(checkpoints[0]["definition"], passages, cases,
                                    ask, answer, staged, checkpoints)
        if selected != prior_definition or not (folder / "blind.json").exists():
            brief = (folder / "brief.txt").read_text(encoding="utf-8")
            write_blind(staged, blind_check(brief, passages, selected, cases, ask, answer))
        write_json(staged / "definition.json", selected)
        status["calls"] = status.get("calls", 0) + ask.calls
        write_json(staged / "status.json", status)
        if selected != prior_definition and (folder / "blind.json").exists():
            provisional = folder / f"provisional-release-{prior_selection}"
            provisional.mkdir(exist_ok=False)
            for name in ("definition.json", "blind.json", "blind-report.md", "blind-model-calls.jsonl"):
                if (folder / name).exists():
                    shutil.copy2(folder / name, provisional / name)
        for artifact in staged.iterdir():
            artifact.replace(folder / artifact.name)
    return read("scorecards.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    print(json.dumps(extend(args.folder), indent=2))
