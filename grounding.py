"""Check that a cited number belongs to the claim's subject or field."""

import re

NUMBER = re.compile(r"(?<!\w)-?\d+(?:[.,]\d+)*(?!\w)")
SEPARATOR = re.compile(r"[;\n]|[.!?]\s+|,\s+|\s+(?:and|while|whereas|but)\s+", re.I)
FILLER = set("a an the is are was were has have had at by of for in on to with it its this that and".split())


def _numeric_clauses(text):
    for clause in SEPARATOR.split(text):
        matches = list(NUMBER.finditer(clause))
        for index, match in enumerate(matches):
            # Include adjacent words so equal values in other clauses cannot validate
            # a claim about a different subject or field.
            start = matches[index - 1].end() if index else 0
            end = matches[index + 1].start() if index + 1 < len(matches) else len(clause)
            context = clause[start:match.start()] + " " + clause[match.end():end]
            labels = set(re.findall(r"[^\W_]+", context.casefold())) - FILLER
            yield match.group().replace(",", ""), labels


def numbers_match_context(answer, sources):
    # shortcut: lexical labels cannot prove semantic entailment or resolve implicit subjects.
    evidence = [pair for source in sources for pair in _numeric_clauses(source)]
    for number, labels in _numeric_clauses(answer):
        ranked = [(len(labels & source_labels), value) for value, source_labels in evidence]
        best = max((score for score, _ in ranked), default=None)
        if best is None or (best, number) not in ranked:
            return False
    return True
