"""Independent minimal positive fixtures for non-operator source constructs."""

import csv
from pathlib import Path
import sys

from repairprint.representation import LANGUAGES, REQUIRES, extract as extract_v1
from repairprint.representation_v2 import extract as extract_v2


ROOT = Path(__file__).resolve().parents[1]
corrected = "--corrected" in sys.argv
OUT = ROOT / ("results/revision_v2/extractor/construct_validation_v2.csv" if corrected
              else "results/revision_v2/extractor/construct_validation.csv")
extract = extract_v2 if corrected else extract_v1


def wrap(language, body):
    if language == "python":
        return "def f(x, y):\n" + "\n".join("    " + line for line in body.split("\n")) + "\n"
    if language == "java":
        return "class T { int f(int x, int y) { " + body + " } }"
    return "int f(int x, int y) { " + body + " }"


# Each tuple is (body, expected coordinate count, marker in every recorded span).
PYTHON = {
    "function": ("return x", 1, "def f"),
    "branch": ("if x:\n    return y\nreturn x", 1, "if x"),
    "loop": ("for i in x:\n    pass\nreturn y", 1, "for i"),
    "break": ("for i in x:\n    break\nreturn y", 1, "break"),
    "continue": ("for i in x:\n    continue\nreturn y", 1, "continue"),
    "switch": ("match x:\n    case 1:\n        return y\n    case _:\n        return x", 1, "match x"),
    "assignment": ("x = y\nreturn x", 1, "x = y"),
    "compound_assignment": ("x += y\nreturn x", 1, "x += y"),
    "index": ("return x[0]", 1, "x[0]"),
    "attribute": ("return x.y", 1, "x.y"),
    "call": ("return g(x)", 1, "g(x)"),
    "arguments": ("return g(x)", 1, "x"),
    "literal_number": ("return 7", 1, "7"),
    "literal_null": ("return None", 1, "None"),
    "return": ("return x", 1, "return x"),
    "yield": ("yield x\nreturn y", 1, "yield x"),
    "exception_raise": ("raise ValueError()", 1, "raise"),
    "exception_handler": ("try:\n    x = y\nexcept ValueError:\n    return x\nreturn y", 1, "except"),
    "try": ("try:\n    x = y\nexcept ValueError:\n    return x\nreturn y", 1, "try"),
    "finally": ("try:\n    x = y\nfinally:\n    return x", 1, "finally"),
    "with": ("with open('x') as z:\n    return z", 1, "with"),
    "assert": ("assert x\nreturn y", 1, "assert"),
}

BRACED = {
    "function": ("return x;", 1, "f("),
    "branch": ("if (x) { return y; } return x;", 1, "if (x)"),
    "loop": ("for (int i=0; i<x; i++) { } return y;", 1, "for ("),
    "break": ("for (int i=0; i<x; i++) { break; } return y;", 1, "break"),
    "continue": ("for (int i=0; i<x; i++) { continue; } return y;", 1, "continue"),
    "switch": ("switch (x) { case 1: return y; default: return x; }", 1, "switch"),
    "assignment": ("x = y; return x;", 1, "x = y"),
    "declaration": ("int z = 1; return z;", 1, "z = 1"),
    "update_expression": ("x++; return x;", 1, "x++"),
    "parameter": ("return x;", 2, "int"),
    "index": ("return x[0];", 1, "x[0]"),
    "attribute": ("return x.y;", 1, "x.y"),
    "call": ("return g(x);", 1, "g(x)"),
    "arguments": ("return g(x);", 1, "x"),
    "literal_number": ("return 7;", 1, "7"),
    "literal_null": ("return NULL;", 1, "NULL"),
    "return": ("return x;", 1, "return x"),
    "exception_raise": ("throw x;", 1, "throw"),
    "exception_handler": ("try { x = y; } catch (...) { return x; } return y;", 1, "catch"),
    "try": ("try { x = y; } catch (...) { return x; } return y;", 1, "try"),
    "finally": ("try { x = y; } finally { return x; }", 1, "finally"),
    "assert": ("assert x; return y;", 1, "assert"),
}


rows = []
for language in LANGUAGES:
    cases = PYTHON if language == "python" else BRACED
    for coordinate, (body, expected, marker) in cases.items():
        if language not in REQUIRES.get(coordinate, LANGUAGES):
            continue
        if coordinate == "literal_null" and language == "cpp":
            body, marker = "return nullptr;", "nullptr"
        if coordinate == "literal_null" and language == "java":
            body, marker = "return null;", "null"
        if coordinate == "exception_handler" or coordinate == "try":
            if language == "java":
                body = "try { x = y; } catch (Exception e) { return x; } return y;"
        source = wrap(language, body)
        values, _, _, _, spans = extract(source, language, trace=True)
        observed = spans.get(coordinate, [])
        snippets = [source.encode()[a:b].decode() for a, b in observed]
        passed = (values["parser_error"] == 0 and values[coordinate] == expected
                  and len(observed) == expected and all(marker in snippet for snippet in snippets))
        rows.append(dict(language=language, coordinate=coordinate, expected=expected,
                         observed=values[coordinate], parser_error=values["parser_error"],
                         expected_marker=marker, observed_spans=" | ".join(snippets),
                         source=source.replace("\n", "\\n"), passed=int(passed)))

with OUT.open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
failures = [row for row in rows if not row["passed"]]
known = set() if corrected else {("python", "yield"), ("cpp", "literal_null")}
if {(row["language"], row["coordinate"]) for row in failures} != known:
    raise AssertionError("unexpected construct fixture discrepancies")
print({"fixtures": len(rows), "passed": len(rows) - len(failures), "failed": len(failures)})
for row in failures:
    print("FAIL", row["language"], row["coordinate"], row["expected"], row["observed"],
          row["parser_error"], row["observed_spans"][:100])
