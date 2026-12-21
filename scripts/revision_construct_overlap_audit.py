"""Scope two overlapping-node counts in the frozen v1 extractor."""

import csv
import json
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

from repairprint.representation import extract


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/revision_v2/extractor"
FIXTURES = (
    ("cpp", "literal_null", "void *f() { return nullptr; }", 1, 2),
    ("python", "yield", "def f(x):\n    yield x\n", 1, 2),
)
for language, coordinate, source, expected, old in FIXTURES:
    values, _, _, raw, _ = extract(source, language, trace=True)
    named = raw["null" if coordinate == "literal_null" else "yield"]
    if values["parser_error"] != 0 or named != expected or values[coordinate] != old:
        raise AssertionError(f"frozen {language}/{coordinate} discrepancy changed")

affected = []
totals = Counter()
for cohort in ("public", "codenet"):
    source = ROOT / "data/processed" / cohort / "records.parquet"
    for batch in pq.ParquetFile(source).iter_batches(columns=["sample_id", "dataset_id", "language", "buggy_code"],
                                                     batch_size=4096):
        for row in batch.to_pylist():
            language = row["language"]
            if language == "cpp":
                coordinate, lexical, named_kind = "literal_null", "nullptr", "null"
            elif language == "python":
                coordinate, lexical, named_kind = "yield", "yield", "yield"
            else:
                continue
            key = (cohort, row["dataset_id"], coordinate)
            totals[*key, "source_rows"] += 1
            if lexical not in (row["buggy_code"] or ""):
                continue
            totals[*key, "lexical_candidates"] += 1
            values, _, _, raw, _ = extract(row["buggy_code"], language, trace=True)
            if values[coordinate] is None:
                totals[*key, "unavailable_due_to_parse_error"] += 1
                continue
            expected_count = raw[named_kind]
            if expected_count != values[coordinate]:
                totals[*key, "affected_rows"] += 1
                affected.append(dict(cohort=cohort, dataset=row["dataset_id"], sample_id=row["sample_id"],
                                     language=language, coordinate=coordinate, v1_count=values[coordinate],
                                     named_node_count=expected_count, excess=values[coordinate] - expected_count))
OUT.mkdir(parents=True, exist_ok=True)
with (OUT / "construct_overlap_affected.csv").open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=["cohort", "dataset", "sample_id", "language",
                                                "coordinate", "v1_count", "named_node_count", "excess"])
    writer.writeheader()
    writer.writerows(affected)
summary = {f"{cohort}/{dataset}/{coordinate}": {metric: totals[cohort, dataset, coordinate, metric]
                                                   for metric in ("source_rows", "lexical_candidates",
                                                                  "unavailable_due_to_parse_error", "affected_rows")}
           for cohort, dataset, coordinate, metric in totals if metric == "source_rows"}
(OUT / "construct_overlap_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
