"""Check that every assigned qualitative code has a stated inclusion rule."""

import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
lines = (ROOT / "qualitative_codebook.md").read_text().splitlines()
codes = {line.split("|")[1].strip() for line in lines if line.startswith("| ") and len(line.split("|")) >= 4}
codes -= {"Code", "---"}
with (ROOT / "qualitative_failure_taxonomy.csv").open(newline="") as handle:
    rows = list(csv.DictReader(handle))
assigned = {row[key] for row in rows for key in ("primary_code", "secondary_code") if row[key]}
undefined = sorted(assigned - codes)
missing_evidence = [row["case_id"] for row in rows if not row["evidence"] or not row["mechanism_status"]]
if undefined or missing_evidence:
    raise AssertionError(dict(undefined=undefined, missing_evidence=missing_evidence))
summary = dict(coded_cases=len(rows), distinct_assigned_codes=len(assigned), undefined_codes=undefined,
               missing_evidence_cases=missing_evidence, scope="researcher-coded illustrative cases; no prevalence inference")
out = ROOT / "results/revision_v2/qualitative/codebook_audit.json"
out.write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
