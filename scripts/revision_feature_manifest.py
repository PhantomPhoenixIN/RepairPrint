"""Inventory supported coordinate/language pairs and current validation depth."""

import csv
from pathlib import Path
import sys

from repairprint.representation import FAMILIES, LANGUAGES, REQUIRES


ROOT = Path(__file__).resolve().parents[1]
corrected = "--corrected" in sys.argv
operator_path = ROOT / "results/revision_v2/extractor/operator_validation.csv"
operator_verified = set()
context_path = ROOT / "results/revision_v2/extractor/context_validation.csv"
context_verified = set()
context_negative = set()
construct_path = ROOT / ("results/revision_v2/extractor/construct_validation_v2.csv" if corrected
                         else "results/revision_v2/extractor/construct_validation.csv")
validity_path = ROOT / ("results/revision_v2/extractor/validity_validation_v2.csv" if corrected
                        else "results/revision_v2/extractor/validity_validation.csv")
validity_positive = set()
validity_negative = set()
if validity_path.exists():
    fixtures = list(csv.DictReader(validity_path.open()))
    validity_positive = {(r["coordinate"], r["language"]) for r in fixtures
                         if r["condition"] == "positive" and int(r["passed"])}
    validity_negative = {(r["coordinate"], r["language"]) for r in fixtures
                         if r["condition"] == "negative" and int(r["passed"])}
construct_verified = set()
construct_discrepancy = set()
if construct_path.exists():
    fixtures = list(csv.DictReader(construct_path.open()))
    construct_verified = {(r["coordinate"], r["language"]) for r in fixtures if int(r["passed"])}
    construct_discrepancy = {(r["coordinate"], r["language"]) for r in fixtures if not int(r["passed"])}
if context_path.exists():
    fixtures = list(csv.DictReader(context_path.open()))
    context_verified = {(r["coordinate"], r["language"]) for r in fixtures
                        if r["condition"] == "positive" and int(r["passed"])}
    context_negative = {(r["coordinate"], r["language"]) for r in fixtures
                        if r["condition"] == "negative" and int(r["passed"])}
if operator_path.exists():
    fixtures = list(csv.DictReader(operator_path.open()))
    for coordinate, language in {(r["coordinate"], r["language"]) for r in fixtures}:
        subset = [r for r in fixtures if r["coordinate"] == coordinate and r["language"] == language]
        if len(subset) == 3 and {int(r["expected"]) for r in subset} == {0, 1, 2} and all(int(r["passed"]) for r in subset):
            operator_verified.add((coordinate, language))
rows = []
for coordinate, family in sorted(FAMILIES.items()):
    for language in LANGUAGES:
        supported = language in REQUIRES.get(coordinate, LANGUAGES)
        operator_ok = (coordinate, language) in operator_verified
        context_ok = (coordinate, language) in context_verified
        construct_ok = (coordinate, language) in construct_verified
        validity_ok = (coordinate, language) in validity_positive
        rows.append(dict(coordinate=coordinate, family=family, language=language,
                         supported=int(supported), comment_invariance_checked=1,
                         unsupported_na_checked=int(not supported),
                         independent_positive_count_fixture=int(operator_ok or context_ok or construct_ok or validity_ok or coordinate in {
                             "function", "branch", "loop", "assignment", "return", "max_loop_depth"}),
                         independent_negative_count_fixture=int(operator_ok or (coordinate, language) in context_negative
                                                                or (coordinate, language) in validity_negative or coordinate in {
                             "branch", "loop", "return", "index", "add"}),
                         multiple_occurrence_count_fixture=int(operator_ok),
                         source_span_fixture=int(operator_ok or construct_ok or (context_ok and coordinate != "max_loop_depth") or (validity_ok and coordinate != "parser_error") or coordinate in {"function", "branch", "loop", "return"}),
                         positive_fixture_discrepancy=int((coordinate, language) in construct_discrepancy),
                         comprehensive_validation_complete=0))
path = ROOT / ("results/revision_v2/extractor/feature_language_manifest_v2.csv" if corrected
               else "results/revision_v2/extractor/feature_language_manifest.csv")
path.parent.mkdir(parents=True, exist_ok=True)
with path.open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
print(f"{len(rows)} combinations; {sum(r['supported'] for r in rows)} supported; "
      f"{len(operator_verified)} operator pairs with positive/negative/multiple/span fixtures; "
      f"{len(context_verified)} context, {len(construct_verified)} construct, and {len(validity_positive)} validity pairs with positive fixtures; "
      f"{len(context_negative)} context pairs with negative fixtures; "
      f"{len(construct_discrepancy)} known discrepancies; full validation pending")
