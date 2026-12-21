"""Combine versioned fixture evidence without upgrading unsupported claims."""

import csv
import json
from pathlib import Path

from repairprint.representation_v3 import VERSION


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/revision_v3/extractor"
OUT.mkdir(parents=True, exist_ok=True)


def read(path):
    return list(csv.DictReader((ROOT / path).open(newline="")))


rows = read("results/revision_v2/extractor/feature_language_manifest_v2.csv")
multiple = {(r["coordinate"], r["language"]) for r in
            read("results/revision_v3/extractor/multiple_fixture_validation.csv") if int(r["passed"])}
zero = {(r["coordinate"], r["language"]) for r in
        read("results/revision_v3/extractor/zero_construct_validation.csv") if int(r["passed"])}
for row in rows:
    pair = row["coordinate"], row["language"]
    if pair in multiple:
        row["multiple_occurrence_count_fixture"] = "1"
    if pair in zero:
        row["independent_negative_count_fixture"] = "1"
    row["extractor_version"] = VERSION
with (OUT / "feature_language_manifest_v3.csv").open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
supported = [r for r in rows if int(r["supported"])]
summary = dict(extractor_version=VERSION, supported_pairs=len(supported),
               positive_fixtures=sum(int(r["independent_positive_count_fixture"]) for r in supported),
               negative_fixtures=sum(int(r["independent_negative_count_fixture"]) for r in supported),
               multiple_fixtures=sum(int(r["multiple_occurrence_count_fixture"]) for r in supported),
               span_fixtures=sum(int(r["source_span_fixture"]) for r in supported),
               comprehensive_validation_complete=sum(int(r["comprehensive_validation_complete"]) for r in supported),
               scope="One positive and zero-count fixture per supported pair; repeated-unit checks omit validity coordinates; nested, malformed and confusable combinations remain")
(OUT / "feature_manifest_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
