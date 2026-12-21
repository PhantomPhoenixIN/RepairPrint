"""Parser-validity fixtures with explicit ERROR and missing-node spans."""

import csv
from pathlib import Path
import sys

from repairprint.representation import LANGUAGES, extract as extract_v1
from repairprint.representation_v2 import extract as extract_v2


ROOT = Path(__file__).resolve().parents[1]
corrected = "--corrected" in sys.argv
extract = extract_v2 if corrected else extract_v1
OUT = ROOT / ("results/revision_v2/extractor/validity_validation_v2.csv" if corrected
              else "results/revision_v2/extractor/validity_validation.csv")
VALID = {
    "python": "def f(x):\n    return x\n",
    "java": "class T { int f() { return 1; } }",
    "c": "int f() { return 1; }",
    "cpp": "int f() { return 1; }",
}
RECOVERY = {
    "python": ("x = )\n", [[0, 5]]),
    "java": ("class T { int f() { @@@ return 1; } }", [[20, 23]]),
    "c": ("int f( { return 1; }", [[0, 20]]),
    "cpp": ("int f( { return 1; }", [[0, 20]]),
}
MISSING = {
    "python": ("def f(:\n pass\n", [[6, 6]]),
    "java": ("class T { int f( { return 1; } }", [[16, 16]]),
    "c": ("int f() { return (1; }", [[19, 19]]),
    "cpp": ("int f() { return (1; }", [[19, 19]]),
}


rows = []
for language in LANGUAGES:
    for coordinate, source, expected, spans in (("parser_error", RECOVERY[language][0], 1, []),
                                                ("recovery_region", RECOVERY[language][0], 1, RECOVERY[language][1]),
                                                ("missing_node", MISSING[language][0], 1, MISSING[language][1])):
        values, _, _, _, locations = extract(source, language, trace=True)
        observed = locations.get(coordinate, [])
        rows.append(dict(language=language, coordinate=coordinate, condition="positive",
                         expected=expected, observed=values[coordinate],
                         expected_spans=str(spans), observed_spans=str(observed),
                         source=source.replace("\n", "\\n"),
                         passed=int(values[coordinate] == expected and observed == spans)))
    source = VALID[language]
    values, _, _, _, locations = extract(source, language, trace=True)
    for coordinate in ("parser_error", "recovery_region", "missing_node"):
        observed = locations.get(coordinate, [])
        rows.append(dict(language=language, coordinate=coordinate, condition="negative",
                         expected=0, observed=values[coordinate], expected_spans="[]",
                         observed_spans=str(observed), source=source.replace("\n", "\\n"),
                         passed=int(values[coordinate] == 0 and not observed)))

with OUT.open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
failures = [row for row in rows if not row["passed"]]
print({"fixtures": len(rows), "passed": len(rows) - len(failures), "failed": len(failures)})
for row in failures:
    print("FAIL", row)
if failures:
    raise SystemExit(1)
