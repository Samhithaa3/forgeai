# ForgeAI

Give the factory an agent brief and a document folder. It interviews the requester, checks which capabilities the sources support, writes a portable agent definition, generates tests, runs them and applies bounded repairs. The web workbench shows the resulting agent, scorecard and source passages. Every build also works unattended from the command line.

## Demonstration results

| Agent | Baseline | Prompt repair | Numbered evidence repair | Blind check |
| --- | --- | --- | --- | --- |
| Campus equipment loans | 7/20 | 6/20 | 10/20 | 2/4 |
| Workshop spare parts | 8/20 | 8/20 | 11/20 | 2/4 |

These tables and the saved reports record the original demo executions. The current code adds a check that ties numeric claims to their source labels, plus recovery for builds interrupted by a server restart and support for plain-language arithmetic prompts. A fresh build uses the current checks and can score differently.

The same 20 questions were used at every iteration within each demo. After a prompt-only repair, the next change asked the model to select numbered excerpts. The runner mapped its selections back to source IDs and checked the answer. Both final releases selected this version. The blind check used evidence excluded from the development questions. Prior release snapshots are retained alongside the final artifacts.

For an interview walkthrough, open the workshop example and ask **How many BR-6204 are on hand?** The saved catalogue says 20. Click the inventory citation to inspect the row. In case q08 the baseline refused a supported price question. The final release returned the correct $21 per pack and included extra catalogue citations. The remaining weaknesses include unnecessary citations, unsupported refusals and incomplete answers across documents. Review the [parts report](demos/parts/run/report.md) and [equipment report](demos/equipment/run/report.md) for the case-level outcomes.

## Run locally

Requires Python 3.9 or newer and a small instruction model served through a chat-completions API. Install the PDF reader with `python3 -m pip install -r requirements.txt` in a virtual environment. The CLI can read text-based PDFs, Markdown, text and CSV. The browser accepts Markdown, text and CSV.

On an Intel Mac, run `./start-model.sh` in one terminal. It downloads and verifies the Qwen2.5-1.5B-Instruct Q4_K_M weights and llama.cpp b12823 once, then serves inference on loopback. On other platforms, install the matching llama.cpp release and run:

```sh
llama-server -m /path/to/qwen2.5-1.5b-instruct-q4_k_m.gguf --alias forge-qwen --host 127.0.0.1 --port 8973 -c 16384
```

Run one workbench server per checkout. In a second terminal, from this directory, run `python3 serve.py` and open [Agent Factory](http://127.0.0.1:8974/factory.html). The workshop spare-parts agent opens ready to chat, with its saved report beside it. The campus equipment-loan brief and source files are preloaded in **Build an agent**. Choose **Build agent** to run the factory on them. Building and asking fresh questions require model inference. The separate Field Desk page retains the earlier browser-only extractive model.

A different OpenAI-compatible model service can be configured with `FORGE_MODEL_URL` (base URL ending in /v1), `FORGE_MODEL` and optional `FORGE_API_KEY`. It must support JSON-object completions. A remote endpoint receives the prompts and source excerpts. The default configuration uses only the local model. The optional weather tool sends coordinates to Open-Meteo when selected and invoked.

## Review from the CLI

```sh
python3 forge.py build --brief demos/equipment/brief.txt --docs demos/equipment/docs --out runs/equipment-review
python3 forge.py chat runs/equipment-review "Which kits cannot be renewed?"
python3 -m unittest discover -v
```

Use a fresh output folder for every build. For an unseen brief replace both input paths. Add `--interactive` to answer up to five questions. Without this flag the factory records the questions and continues unattended. Omit the question on the chat command for an interactive conversation of standalone queries. The runner reads the selected definition and frozen passages directly from disk.

## What to inspect

- **Requirements and definition.** Inspect the interpreted scope, requested audience, tone, clarification questions, source support and gaps. Compare the initial and selected definitions to see the retrieval configuration, tools, output contract and instructions that were actually used.
- **Generated test set.** Each demo contains 20 fixed cases. Check a question against its expected facts and passages. The generation log retains the raw model output, and each question identifies whether it came from the model or an evidence-based template.
- **Repairs.** The system scores a baseline and up to two revised definitions. The optimizer can widen retrieval or add targeted instructions. Compare each case before and after the change. The selected definition is the best scored version, with fewer hallucination failures breaking ties.
- **Judging.** The deterministic rubric checks retrieval, citations, expected content, numbers, refusal behavior and certain contradictions. It can reject a correct paraphrase or accept a claim whose meaning differs from overlapping words. Passage IDs and the model's text remain available for manual review.
- **Blind evidence check.** After selection, evaluate extra cases drawn from unused facts. The blind report identifies overlap screening, evidence exhaustion and the score. Its results do not feed the optimizer.
- **Repeatability.** A run stores a source snapshot, brief, generated definitions, per-call model metadata, test set, case-level results and a human-readable failure report. Results reflect the model and hardware used. Both demo input folders include the synthetic-data prompts.

## Replay a changed document

Copy a demo document folder to a new location and edit one rule or one CSV cell. From the saved run, choose an affected case ID in `evals.json`. Run `python3 replay.py demos/parts/run /path/to/revised/docs --case q01 --out /tmp/replay.json` using that ID. Omit the case selector to replay all questions. The report compares the expected evidence with the changed source and preserves the original result. Ambiguous changes remain open for review.

The [recorded q07 replay](demos/parts/replay/result.json) changed the BLT-M08 category from standard to food-contact. The regenerated agent answered food-contact. The checker preserved the previous passing answer and marked the old expected value stale. To repeat it with the committed replacement file:

```sh
mkdir -p runs/revised-docs
cp demos/parts/docs/* runs/revised-docs/
cp demos/parts/replay/inventory.csv runs/revised-docs/
python3 replay.py demos/parts/run runs/revised-docs --case q07
```

## Source layout

`factory.py` handles documents, intake, generation, registry tools and grounded answers. `evaluation.py` generates fixed test cases, grades them and selects repairs. `blind.py` and `replay.py` implement the additional checks. `forge.py` owns model calls and the CLI. `serve.py` exposes the local workbench under `dist/`. The two completed demonstration bundles live under `demos/equipment/run/` and `demos/parts/run/`.
