"""Independent positive and zero-count context fixtures with byte-span checks."""

import csv
from pathlib import Path

from repairprint.representation import LANGUAGES, REQUIRES, extract


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/revision_v2/extractor/context_validation.csv"


def wrap(language, body):
    if language == "python":
        return "def f(x, y):\n" + "\n".join("    " + line for line in body.split("\n")) + "\n"
    if language == "java":
        return "class T { int f(int x, int y) { " + body + " } }"
    return "int f(int x, int y) { " + body + " }"


PYTHON = {
    "index_in_loop": ("for i in x:\n    y[i] = i\nreturn y", 1, "y[i]"),
    "assignment_in_loop": ("for i in x:\n    y = i\nreturn y", 1, "y = i"),
    "compound_in_loop": ("for i in x:\n    y += i\nreturn y", 1, "y += i"),
    "break_in_loop": ("for i in x:\n    break\nreturn y", 1, "break"),
    "return_in_loop": ("for i in x:\n    return i\nreturn y", 1, "return i"),
    "return_in_branch": ("if x:\n    return y\nreturn x", 1, "return y"),
    "index_in_branch": ("if x:\n    return y[0]\nreturn x", 1, "y[0]"),
    "condition_operators": ("if x < y:\n    return x\nreturn y", 1, "<"),
    "iteration_condition_operators": ("while x < y:\n    x += 1\nreturn x", 1, "<"),
    "return_operators": ("return x + y", 1, "+"),
    "max_loop_depth": ("for i in x:\n    for j in y:\n        pass\nreturn x", 2, "for i in x"),
    "adjusted_iteration_extent": ("for i in range(x + 1):\n    pass\nreturn x", 1, "+"),
}

BRACED = {
    "index_in_loop": ("for (int i=0; i<x; i++) { y[i] = i; } return y;", 1, "y[i]"),
    "assignment_in_loop": ("for (int i=0; i<x; i++) { y = i; } return y;", 1, "y = i"),
    "break_in_loop": ("for (int i=0; i<x; i++) { break; } return y;", 1, "break;"),
    "return_in_loop": ("for (int i=0; i<x; i++) { return i; } return y;", 1, "return i;"),
    "return_in_branch": ("if (x) { return y; } return x;", 1, "return y;"),
    "index_in_branch": ("if (x) { return y[0]; } return x;", 1, "y[0]"),
    "condition_operators": ("if (x < y) { return x; } return y;", 1, "<"),
    "iteration_condition_operators": ("while (x < y) { x++; } return x;", 1, "<"),
    "return_operators": ("return x + y;", 1, "+"),
    "max_loop_depth": ("for (int i=0; i<x; i++) { for (int j=0; j<y; j++) { } } return x;", 2, "for (int i"),
    "adjusted_iteration_extent": ("while (x < y + 1) { x++; } return x;", 1, "+"),
}


rows = []
for language in LANGUAGES:
    cases = PYTHON if language == "python" else BRACED
    for coordinate, (body, expected, marker) in cases.items():
        if language not in REQUIRES.get(coordinate, LANGUAGES):
            continue
        source = wrap(language, body)
        values, _, _, _, spans = extract(source, language, trace=True)
        observed = spans.get(coordinate, [])
        snippets = [source.encode()[a:b].decode() for a, b in observed]
        span_ok = (coordinate == "max_loop_depth" and not observed) or (
            len(observed) == expected and all(marker in snippet for snippet in snippets))
        # max_loop_depth is a scalar maximum; it has no source span by design.
        passed = values["parser_error"] == 0 and values[coordinate] == expected and span_ok
        rows.append(dict(language=language, coordinate=coordinate, condition="positive", expected=expected,
                         observed=values[coordinate], parser_error=values["parser_error"],
                         expected_marker=marker, observed_spans=" | ".join(snippets),
                         source=source.replace("\n", "\\n"), passed=int(passed)))
        # A parsed function with no loop, branch, or operator is a zero-count
        # control for every supported context coordinate in this language.
        neutral = wrap(language, "return x" if language == "python" else "return x;")
        neutral_values, _, _, _, neutral_spans = extract(neutral, language, trace=True)
        neutral_observed = neutral_spans.get(coordinate, [])
        rows.append(dict(language=language, coordinate=coordinate, condition="negative", expected=0,
                         observed=neutral_values[coordinate], parser_error=neutral_values["parser_error"],
                         expected_marker="", observed_spans=" | ".join(
                             neutral.encode()[a:b].decode() for a, b in neutral_observed),
                         source=neutral.replace("\n", "\\n"),
                         passed=int(neutral_values["parser_error"] == 0
                                    and neutral_values[coordinate] == 0 and not neutral_observed)))

with OUT.open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
failures = [row for row in rows if not row["passed"]]
print({"fixtures": len(rows), "passed": len(rows) - len(failures), "failed": len(failures)})
for row in failures:
    print("FAIL", row["language"], row["coordinate"], row["expected"], row["observed"], row["observed_spans"])
if failures:
    raise SystemExit(1)
