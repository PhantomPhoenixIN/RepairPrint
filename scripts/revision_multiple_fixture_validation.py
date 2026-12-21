"""Independent two-occurrence checks by duplicating positive construct fixtures."""

import csv
import json
from pathlib import Path

from repairprint.representation_v3 import VERSION, extract


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/revision_v3/extractor"
OUT.mkdir(parents=True, exist_ok=True)


def duplicate(source, language):
    if language == "python":
        assert source.startswith("def f(")
        second = source.replace("def f(", "def g(", 1)
    elif language == "java":
        assert source.startswith("class T {")
        second = source.replace("class T {", "class U {", 1)
        second = second.replace(" f(", " g(", 1)
    else:
        assert source.startswith("int f(")
        second = source.replace("int f(", "int g(", 1)
    return source + "\n" + second


cases = []
for file, family in (("construct_validation_v2.csv", "construct"),
                     ("context_validation.csv", "context")):
    path = ROOT / "results/revision_v2/extractor" / file
    for row in csv.DictReader(path.open(newline="")):
        if family == "context" and row["condition"] != "positive":
            continue
        if int(row["passed"]) != 1:
            raise AssertionError("input fixture failed: " + str(row))
        cases.append((family, row))

rows = []
for family, row in cases:
    language, coordinate = row["language"], row["coordinate"]
    source = row["source"].replace("\\n", "\n")
    original = extract(source, language, trace=True)
    combined = duplicate(source, language)
    values, _, _, _, spans = extract(combined, language, trace=True)
    first = original[0][coordinate]
    expected = first if coordinate == "max_loop_depth" else 2 * first
    observed = values[coordinate]
    seen_spans = spans.get(coordinate, [])
    expected_spans = 0 if coordinate == "max_loop_depth" else 2 * len(original[4].get(coordinate, []))
    passed = values["parser_error"] == 0 and observed == expected and len(seen_spans) == expected_spans
    rows.append(dict(family=family, language=language, coordinate=coordinate,
                     original_count=first, expected=expected, observed=observed,
                     expected_spans=expected_spans, observed_spans=len(seen_spans),
                     parser_error=values["parser_error"], passed=int(passed)))

with (OUT / "multiple_fixture_validation.csv").open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
summary = dict(extractor_version=VERSION, fixtures=len(rows), passed=sum(r["passed"] for r in rows),
               failed=sum(not r["passed"] for r in rows),
               scope="Duplicate positive source units; parser count and source span cardinality only")
(OUT / "multiple_fixture_validation.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
for row in rows:
    if not row["passed"]:
        print("FAIL", row)

# A separate parsed source with no target construct supplies a zero-count
# control for every coordinate except those required by the wrapper itself.
BASE = {
    "python": "def f(x, y):\n    return x\n",
    "java": "class T { int f(int x, int y) { return x; } }",
    "c": "int f(int x, int y) { return x; }",
    "cpp": "int f(int x, int y) { return x; }",
}
EMPTY_UNIT = {
    "python": "x = 1\n",
    "java": "class T {}\n",
    "c": "int x;\n",
    "cpp": "int x;\n",
}
zero_rows = []
for family, row in cases:
    language, coordinate = row["language"], row["coordinate"]
    source = EMPTY_UNIT[language] if coordinate in {"function", "parameter", "return"} else BASE[language]
    values, _, _, _, spans = extract(source, language, trace=True)
    observed_spans = spans.get(coordinate, [])
    passed = values["parser_error"] == 0 and values[coordinate] == 0 and not observed_spans
    zero_rows.append(dict(family=family, language=language, coordinate=coordinate,
                          expected=0, observed=values[coordinate],
                          span_count=len(observed_spans), parser_error=values["parser_error"],
                          passed=int(passed)))
with (OUT / "zero_construct_validation.csv").open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(zero_rows[0]))
    writer.writeheader()
    writer.writerows(zero_rows)
zero_summary = dict(extractor_version=VERSION, fixtures=len(zero_rows),
                    passed=sum(r["passed"] for r in zero_rows),
                    failed=sum(not r["passed"] for r in zero_rows),
                    scope="Independent parsed no-target source; empty unit for function, return and parameter counts")
(OUT / "zero_construct_validation.json").write_text(json.dumps(zero_summary, indent=2) + "\n")
print(json.dumps(zero_summary, indent=2))
for row in zero_rows:
    if not row["passed"]:
        print("FAIL", row)
