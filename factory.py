"""ForgeAI intake, grounding checks, portable definitions and generic runner."""

import ast
import csv
import json
import math
import operator
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

from grounding import NUMBER, numbers_match_context


PROMPTS = Path(__file__).with_name("factory_prompts")
CHUNKING = {"max_chars": 850, "overlap_chars": 110, "csv": "one row per passage", "pdf": "page-local"}
RETRIEVAL = {"method": "weighted_term_overlap", "top_k": 3, "min_score": 0.22, "query_expansion": {}}
REFUSAL = "I couldn’t verify an answer from the available sources or enabled tools."
DEFAULT_SYSTEM = "Answer questions within the agent’s supported scope. Use clear, concise language."
OUTPUT_CONTRACT = {
    "answer": "string", "refused": "boolean", "citations": "array of source IDs",
    "retrieved": "array of document passage IDs", "tools_used": "array of registry names",
}
TOOLS = {
    "csv_lookup": "Find relevant rows in uploaded CSV files.",
    "calculator": "Evaluate arithmetic expressions with +, -, *, / and parentheses.",
    "current_date": "Read the current date in UTC.",
    "weather": "Read current temperature and wind speed from Open-Meteo using supplied coordinates.",
}
TOOL_TRIGGERS = {
    "csv_lookup": r"\b(csv|catalog(?:ue)?|inventory|sku|lookup|look up)\b",
    "calculator": r"\b(calculat\w*|arithmetic|comput\w*|sum|add up|total cost|extended price|multiply)\b",
    "current_date": r"\b(current date|today.s date|date today|utc date|current day)\b",
    "weather": r"\b(weather|forecast|current temperature|wind speed)\b",
}
INTAKE_PLACEHOLDERS = {
    "short name", "scope", "intended users", "response style", "specific topic",
    "concrete question types requested", "topic outside the desired scope", "explicit restriction",
    "question", "string", "null", "n/a",
}
STOP = set("""a an and are as at be can could did do does for from had has have how i if in into is it its
 me may might of on or our please should so than that the their them there these they this to us use was we
 were what when where which who why will with would you your tell need want provide explain ask answer
 assistant help user using based about document documents information question questions""".split())


def _chunks(text):
    text = re.sub(r"[ \t]+", " ", text).strip()
    width, overlap = CHUNKING["max_chars"], CHUNKING["overlap_chars"]
    start = 0
    while start < len(text):
        end = min(start + width, len(text))
        if end < len(text):
            for separator in ("\n\n", "\n", ". ", " "):
                boundary = text.rfind(separator, start + width // 2, end)
                if boundary > start:
                    end = boundary + len(separator)
                    break
        yield text[start:end].strip()
        if end == len(text):
            break
        start = text.find(" ", end - overlap, end)
        start = end if start == -1 else start + 1


def ingest(folder: Path) -> list[dict]:
    folder = Path(folder)
    if not folder.is_dir():
        raise ValueError(f"Document folder does not exist: {folder}")
    passages = []
    for path in sorted(folder.rglob("*")):
        if not path.is_file() or path.is_symlink():
            continue
        source = path.relative_to(folder).as_posix()
        if any(part.startswith(".") for part in Path(source).parts):
            continue
        suffix = path.suffix.lower()
        if suffix == ".csv":
            with path.open(encoding="utf-8-sig", newline="") as handle:
                reader = csv.DictReader(handle)
                for n, row in enumerate(reader, 2):
                    row = {str(key): value.strip() for key, value in row.items() if key and value}
                    if row:
                        passages.append({"id": f"{source}#row{n}", "source": source, "kind": "csv",
                                         "text": "; ".join(f"{k}: {v}" for k, v in row.items())})
            continue
        if suffix == ".pdf":
            try:
                from pypdf import PdfReader
            except ImportError as exc:
                raise RuntimeError("PDF ingestion requires pypdf. Install the project requirements.") from exc
            pages = [page.extract_text() or "" for page in PdfReader(path).pages]
            if not any(page.strip() for page in pages):
                raise ValueError(f"{source} has no extractable text. Supply an OCR or text export.")
        elif suffix in {".txt", ".md", ".markdown"}:
            pages = [path.read_text(encoding="utf-8-sig")]
        else:
            continue
        for page, content in enumerate(pages, 1):
            for n, chunk in enumerate(_chunks(content), 1):
                label = f"p{page}.{n}" if suffix == ".pdf" else str(n)
                passages.append({"id": f"{source}#{label}", "source": source, "text": chunk})
    return passages


def _words(text):
    tokens = set(re.findall(r"[\w]+(?:-[\w]+)*", text.casefold().replace("_", " ")))
    normalized = set()
    for token in tokens - STOP:
        if len(token) <= 1:
            continue
        if len(token) > 5 and token.endswith("ies"):
            token = token[:-3] + "y"
        elif len(token) > 4 and token.endswith("s") and not token.endswith("ss"):
            token = token[:-1]
        normalized.add(token)
    return normalized


def retrieve(passages, question, settings=None):
    settings = settings or RETRIEVAL
    query = _words(question)
    expansions = settings.get("query_expansion", {})
    if isinstance(expansions, dict):
        for key, values in expansions.items():
            if _words(key) & query and isinstance(values, list):
                query.update(_words(" ".join(_strings(values, 10))))
    if not query or not passages:
        return []
    indexed = [(item, _words(f"{item['source']} {item['text']}")) for item in passages]
    counts = Counter(word for _, words in indexed for word in words & query)
    weights = {word: 1 + math.log((len(indexed) + 1) / (counts[word] + 1)) for word in query}
    total = sum(weights.values())
    results = []
    for passage, words in indexed:
        score = sum(weights[word] for word in sorted(query & words)) / total
        if score and score >= float(settings.get("min_score", RETRIEVAL["min_score"])):
            results.append({**passage, "score": round(score, 4)})
    results.sort(key=lambda item: (-item["score"], item["id"]))
    return results[:max(1, min(12, int(settings.get("top_k", RETRIEVAL["top_k"]))))]


def _strings(value, limit):
    if not isinstance(value, list):
        return []
    return list(dict.fromkeys(item.strip()[:500] for item in value
                              if isinstance(item, str) and item.strip()))[:limit]


def _string(value, default):
    return value.strip()[:1200] if isinstance(value, str) and value.strip() else default


def _intake_text(value, default=""):
    text = _string(value, default)
    return default if text.strip(" .").casefold() in INTAKE_PLACEHOLDERS else text


def _brief_topics(brief, pattern):
    matches = re.findall(pattern + r"\s+([^.!?;\n]+)", brief, re.IGNORECASE)
    return list(dict.fromkeys(
        part.strip(" ,") for match in matches
        for part in re.split(r"\s*(?:,|\band\b|\bor\b)\s*", match)
        if part.strip(" ,")))


def _json(ask, prompt, payload):
    system = (PROMPTS / f"{prompt}.txt").read_text(encoding="utf-8")
    reply = ask(system, json.dumps(payload, ensure_ascii=False))
    if isinstance(reply, str):
        decoder = json.JSONDecoder()
        for match in re.finditer(r"\{", reply):
            try:
                value, _ = decoder.raw_decode(reply[match.start():])
                if isinstance(value, dict):
                    return value
            except json.JSONDecodeError:
                continue
    return {}


def _brief_tools(brief, passages):
    exclusions = re.findall(
        r"\b(?:never|do not|don['’]t|must not|cannot|can['’]t|avoid|exclude|disable|without|no)\b"
        r"[^.!?;]{0,90}", brief, re.IGNORECASE)
    tools = [tool for tool, trigger in TOOL_TRIGGERS.items()
             if re.search(trigger, brief, re.IGNORECASE)
             and not any(re.search(trigger, clause, re.IGNORECASE) for clause in exclusions)]
    if "csv_lookup" in tools and not any(_is_csv(p) for p in passages):
        tools.remove("csv_lookup")
    return tools


def _source_context(passages, brief, limit=10):
    selected = retrieve(passages, brief, {"top_k": limit, "min_score": 0})
    seen = {item["id"] for item in selected}
    selected.extend(item for item in passages if item["id"] not in seen)
    return [{"id": item["id"], "text": item["text"][:650]} for item in selected[:limit]]


def _capabilities(value, brief):
    if isinstance(value, list):
        candidates = [(item.get("name"), item.get("description")) for item in value
                      if isinstance(item, dict)]
        candidates = [(_intake_text(name), _intake_text(desc)) for name, desc in candidates]
        wanted = _words(brief)
        candidates = [(name, desc or name) for name, desc in candidates
                      if name and _words(f"{name} {desc}") & wanted]
        if candidates:
            return list(dict.fromkeys(candidates))[:8]
    clauses = re.split(r"(?<=[.!?])\s+|;\s*", brief)
    return [(item.strip()[:90], item.strip()) for item in clauses if item.strip()][:8]


def _is_csv(passage):
    return passage.get("kind") == "csv" or passage["source"].lower().endswith(".csv")


def _ground(ask, name, description, passages, tools):
    topic = _words(f"{name} {description}")
    available_tools = [tool for tool in tools if re.search(
        TOOL_TRIGGERS[tool], f"{name} {description}", re.IGNORECASE)]
    bounded_tool = next((tool for tool in available_tools
                         if tool != "csv_lookup" and name.casefold() == tool.replace("_", " ")
                         and description == TOOLS[tool]), None)
    candidates = retrieve(passages, f"{name} {description}", {"top_k": 6, "min_score": 0})
    candidates = [item for item in candidates if topic & _words(item["text"])]
    evidence = []
    if bounded_tool:
        status, reason = "supported", f"The enabled {bounded_tool} tool supplies this operation."
    elif not candidates:
        status, reason = "unsupported", "No relevant source excerpt was found."
    else:
        options = [{"index": index, "text": item["text"]}
                   for index, item in enumerate(candidates, 1)]
        result = _json(ask, "ground", {"capability": description, "sources": options,
                                       "tools": {tool: TOOLS[tool] for tool in available_tools}})
        picks = result.get("source_indices")
        if isinstance(picks, list) and result.get("status") in ("supported", "partial"):
            indices = dict.fromkeys(index for index in picks
                                   if type(index) is int and 1 <= index <= len(candidates))
            evidence = [{"id": candidates[index - 1]["id"], "quote": candidates[index - 1]["text"]}
                        for index in indices]
        if evidence and result.get("status") == "supported":
            status, reason = "supported", "The selected source excerpts supply facts for this capability."
        elif evidence:
            status, reason = "partial", "The selected source excerpts support only part of this capability."
        else:
            status, reason = "unsupported", "No directly supporting source excerpt was verified."
    return {"name": name, "description": description, "status": status,
            "evidence": list(dict.fromkeys(item["id"] for item in evidence)),
            "evidence_quotes": evidence, "tools": available_tools, "reason": reason}



def build(brief, passages, ask, interactive=False):
    brief = brief.strip()
    if not brief:
        raise ValueError("The brief must describe what the agent should do.")

    def intake(text):
        return _json(ask, "intake", {"brief": text, "sources": _source_context(passages, text),
                                     "registry": TOOLS})

    proposal = intake(brief)
    questions = [item for item in _strings(proposal.get("clarification_questions"), 5)
                 if _intake_text(item)]
    clarifications = {}
    if interactive:
        for question in questions:
            response = input(f"{question} ").strip()
            if response:
                clarifications[question] = response
        if clarifications:
            brief += "\nClarifications:\n" + "\n".join(f"{q} {a}" for q, a in clarifications.items())
            proposal = intake(brief)

    tools = _brief_tools(brief, passages)
    topics = _capabilities(proposal.get("capabilities"), brief)
    exclusions = _brief_topics(brief, r"\b(?:flag|refuse|decline|mark)\s+unsupported\s+"
                                     r"(?:requests?|topics?)\s+(?:such as|like|including)")
    for topic in _brief_topics(brief, r"\b(?:answer|respond to) questions about"):
        terms = _words(topic)
        if terms and not any(terms <= _words(name) for name, _ in topics):
            topics.append((topic, topic))
    excluded_terms = {_flat(topic) for topic in exclusions}
    topics = [(name, desc) for name, desc in topics if _flat(name) not in excluded_terms]
    for tool in tools:
        if tool != "csv_lookup" or not any(
                re.search(TOOL_TRIGGERS[tool], f"{n} {d}", re.IGNORECASE) for n, d in topics):
            topics.append((tool.replace("_", " ").capitalize(), TOOLS[tool]))
    grounded_topics = topics[:12]
    capabilities = [_ground(ask, name, description, passages, tools)
                    for name, description in grounded_topics]
    unverified = [(name, description, "Source review budget exhausted.") for name, description in topics[12:]]
    unverified.extend((topic, topic, "The brief explicitly requires this topic to be treated as unsupported.")
                      for topic in exclusions)
    capabilities.extend({"name": name, "description": description, "status": "unsupported",
                         "evidence": [], "evidence_quotes": [], "tools": [], "reason": reason}
                        for name, description, reason in unverified)
    refusal_topics = [item for item in _strings(proposal.get("must_refuse"), 10) if _intake_text(item)]
    refusal_topics.extend(exclusions)
    refusal_topics.extend(f"Unsupported portions of {item['name']}" for item in capabilities
                          if item["status"] in {"unsupported", "partial"}
                          and _flat(item["name"]) not in excluded_terms)
    objective = _intake_text(proposal.get("objective"), brief)
    if len(_words(objective)) < 3:
        objective = brief
    requirements = {
        "agent_name": _intake_text(proposal.get("agent_name"), "Document Assistant")[:100],
        "objective": objective,
        "audience": _intake_text(proposal.get("audience"), "Audience not specified"),
        "tone": _intake_text(proposal.get("tone"), "Clear, concise and professional"),
        "scope": [item["name"] for item in capabilities if item["status"] != "unsupported"],
        "capabilities": capabilities,
        "must_answer": [item["name"] for item in capabilities if item["status"] == "supported"],
        "must_refuse": list(dict.fromkeys(refusal_topics)),
        "constraints": [item for item in _strings(proposal.get("constraints"), 10)
                        if _intake_text(item)],
        "clarification_questions": questions,
        "clarification_answers": clarifications,
        "tools": tools,
    }
    draft_context = {
        **requirements,
        "capabilities": [{key: value for key, value in item.items() if key != "evidence_quotes"}
                         for item in capabilities[:12]],
    }
    draft = _json(ask, "definition", draft_context)
    retrieval = dict(RETRIEVAL)
    for key, low, high in (("top_k", 2, 6), ("min_score", 0.12, 0.40),
                           ("context_chars", 450, CHUNKING["max_chars"])):
        proposed = draft.get(key)
        if type(proposed) in (int, float) and math.isfinite(proposed):
            retrieval[key] = max(low, min(high, proposed))
    expansions = draft.get("query_expansion")
    if isinstance(expansions, dict):
        retrieval["query_expansion"] = {key[:60]: _strings(value, 4)
                                        for key, value in list(expansions.items())[:12]}
    definition = {
        "format_version": 1,
        "name": requirements["agent_name"],
        "objective": requirements["objective"],
        "audience": requirements["audience"],
        "capabilities": capabilities,
        "must_refuse": requirements["must_refuse"],
        "system_prompt": _intake_text(draft.get("system_prompt"), DEFAULT_SYSTEM),
        "chunking": dict(CHUNKING),
        "retrieval": retrieval,
        "tools": tools,
        "output_contract": dict(OUTPUT_CONTRACT),
    }
    return requirements, definition


_BINOPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
           ast.Div: operator.truediv}


def _calculate(expression):
    if len(expression) > 90 or not re.fullmatch(r"[0-9.()+*/ -]+", expression):
        raise ValueError("Invalid arithmetic input")

    def evaluate(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            result = node.value
        elif isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
            result = _BINOPS[type(node.op)](evaluate(node.left), evaluate(node.right))
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = evaluate(node.operand)
            result = -value if isinstance(node.op, ast.USub) else value
        else:
            raise ValueError("Unsupported arithmetic operation")
        if not math.isfinite(result) or abs(result) > 10 ** 15:
            raise ValueError("Arithmetic exceeds range")
        return result

    return format(evaluate(ast.parse(expression.strip(), mode="eval").body), ".12g")


def _weather(lat, lon):
    if not -90 <= lat <= 90 or not -180 <= lon <= 180:
        raise ValueError("Coordinates are out of range")
    params = urlencode({"latitude": lat, "longitude": lon,
                        "current": "temperature_2m,wind_speed_10m"})
    with urlopen(f"https://api.open-meteo.com/v1/forecast?{params}", timeout=5) as response:
        data = json.loads(response.read(32768))
    current = data["current"]
    units = data["current_units"]
    return (f"Open-Meteo at {lat}, {lon}, {current['time']} UTC: "
            f"temperature {current['temperature_2m']} {units['temperature_2m']}, "
            f"wind speed {current['wind_speed_10m']} {units['wind_speed_10m']}.")


def _calculator_expression(question, ask):
    expression = re.search(r"(?<![\w.+-])[+-]? *[\d.(][\d.() ]*[+*/-] *[-+\d.(][\d.()+*/ -]*", question)
    if expression and not re.search(r"\d{4}-\d{2}-\d{2}", expression[0]):
        try:
            return expression[0].strip(), _calculate(expression[0])
        except (ValueError, ArithmeticError, SyntaxError):
            pass
    if ask is None or len(NUMBER.findall(question)) < 2:
        return None
    if not re.search(TOOL_TRIGGERS["calculator"] + r"|\b(?:cost|price|difference|divide|times|plus|minus|per)\b", question, re.I):
        return None
    proposal = _json(ask, "calculate", {"question": question}).get("expression")
    if not isinstance(proposal, str):
        return None
    operands = Counter(re.findall(r"\d+(?:\.\d+)?", proposal))
    supplied = Counter(value.lstrip("-").replace(",", "") for value in NUMBER.findall(question))
    if sum(operands.values()) < 2 or operands - supplied:
        return None
    try:
        return proposal.strip(), _calculate(proposal)
    except (ValueError, ArithmeticError, SyntaxError):
        return None


def _tool_results(enabled, passages, question, settings, ask):
    results = []
    used = []
    if "csv_lookup" in enabled:
        rows = retrieve([p for p in passages if _is_csv(p)], question, settings)
        if rows:
            results.extend(rows)
            used.append("csv_lookup")
    if "calculator" in enabled:
        calculation = _calculator_expression(question, ask)
        if calculation is not None:
            expression, result = calculation
            results.append({"id": "tool:calculator", "text": f"{expression} = {result}"})
            used.append("calculator")
    if "current_date" in enabled and re.search(TOOL_TRIGGERS["current_date"], question, re.I):
        results.append({"id": "tool:current_date",
                        "text": f"The current UTC date is {datetime.now(timezone.utc).date().isoformat()}."})
        used.append("current_date")
    if "weather" in enabled and re.search(TOOL_TRIGGERS["weather"], question, re.I):
        coords = re.search(r"(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)", question)
        if coords:
            try:
                results.append({"id": "tool:weather", "text": _weather(float(coords[1]), float(coords[2]))})
                used.append("weather")
            except (OSError, ValueError, KeyError, TypeError):
                pass
    return results, used


def _flat(text):
    return " ".join(text.split()).casefold()


def _validated_evidence(items, candidates):
    sources = {item["id"]: _flat(item["text"]) for item in candidates}
    verified = []
    if not isinstance(items, list):
        return verified
    for item in items[:10]:
        if not isinstance(item, dict):
            continue
        uid, quote = item.get("id"), item.get("quote")
        if isinstance(uid, str) and isinstance(quote, str) and uid in sources:
            quote = quote.strip()
            if quote and _flat(quote) in sources[uid]:
                verified.append({"id": uid, "quote": quote})
    return verified


def _indexed_options(visible, candidates):
    options = []
    for item, candidate in zip(visible, candidates):
        text = item["text"].strip()
        if "source" in candidate and not _is_csv(candidate):
            excerpts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])|\n+", text)
        else:
            excerpts = [text]
        options.extend({"id": item["id"], "quote": excerpt.strip(),
                        "source": candidate.get("source", item["id"])}
                       for excerpt in excerpts if excerpt.strip())
    return options


def _indexed_response(ask, payload, visible, candidates):
    options = _indexed_options(visible, candidates)
    payload["sources"] = [{"index": index, "source": option["source"], "text": option["quote"]}
                          for index, option in enumerate(options, 1)]
    result = _json(ask, "answer_indexed", payload)
    action = result.get("action")
    picks = result.get("evidence")
    if not isinstance(picks, list) or any(type(n) is not int or not 1 <= n <= len(options) for n in picks):
        return {}
    return {"answer": result.get("answer"), "refused": action != "answer",
            "clarification": action == "clarify" and not picks,
            "evidence": [options[n - 1] for n in dict.fromkeys(picks)]}


def answer(definition, passages, question, ask):
    settings = definition.get("retrieval", RETRIEVAL)
    enabled = [tool for tool in definition.get("tools", []) if tool in TOOLS]
    matches = retrieve(passages, question, settings)
    tool_matches, used = _tool_results(enabled, passages, question, settings, ask)
    candidates = list({item["id"]: item for item in matches + tool_matches}.values())
    answer_result = {"answer": REFUSAL, "refused": True, "citations": [],
                     "retrieved": [item["id"] for item in candidates if "source" in item],
                     "tools_used": used}
    if not candidates and not re.search(r"\b(it|this|that|they|them)\b", question, re.I):
        return answer_result
    context_chars = int(settings.get("context_chars", CHUNKING["max_chars"]))
    visible = [{"id": p["id"], "text": p["text"][:context_chars]} for p in candidates]
    payload = {
        "role": definition.get("system_prompt", DEFAULT_SYSTEM),
        "capabilities": [{
            "name": item["name"], "description": item["description"], "status": item["status"]
        } for item in definition.get("capabilities", [])],
        "refusal_boundaries": definition.get("must_refuse", []),
        "question": question,
        "sources": visible,
    }
    if definition.get("answer_mode") == "indexed_evidence":
        row = _indexed_response(ask, payload, visible, candidates)
    else:
        row = _json(ask, "answer", payload)
    text = _string(row.get("answer"), "")
    evidence = _validated_evidence(row.get("evidence"), visible)
    if row.get("clarification") is True and text.endswith("?") and not evidence:
        return {**answer_result, "answer": text}
    quote_text = " ".join(item["quote"] for item in evidence)
    quote_words = _words(quote_text)
    citation_ids = {item["id"] for item in evidence}
    cited_text = " ".join(item["text"] for item in visible if item["id"] in citation_ids)
    record_pattern = r"\b(?=[a-z0-9-]*[a-z])(?=[a-z0-9-]*[0-9])[a-z0-9]+(?:-[a-z0-9]+)+\b"
    requested_records = set(re.findall(record_pattern, question.casefold()))
    cited_records = set(re.findall(record_pattern, cited_text.casefold()))
    claim_words = [_words(line) for line in re.split(r"(?<=[.!?])\s+|\n+", text)]
    if (row.get("refused") is not False or not text or not evidence or
            not numbers_match_context(text, [item["quote"] for item in evidence]) or
            requested_records - cited_records or
            any(words and len(words & quote_words) / len(words) < 0.30 for words in claim_words)):
        return answer_result
    return {**answer_result, "answer": text, "refused": False,
            "citations": list(dict.fromkeys(item["id"] for item in evidence))}
