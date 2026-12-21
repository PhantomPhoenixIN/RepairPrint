"""Export frozen qualitative Python repair cases with actual candidate source."""

import csv
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "qualitative_case_programs/repair_cases"
OUT.mkdir(parents=True, exist_ok=True)
cases = [r for r in csv.DictReader((ROOT / "qualitative_cases.csv").open()) if r["source"] == "repair"]
wanted = {r["sample_id"] for r in cases}
tasks = {r["sample_id"]: r for r in pq.read_table(ROOT / "data/processed/repair/verified.parquet").to_pylist()
         if r["sample_id"] in wanted}
outcomes = {(r["sample_id"], r["method"], r["sample"]): r
            for r in pq.read_table(ROOT / "results/repair/predictions.parquet").to_pylist()
            if r["sample_id"] in wanted and r["method"] in {"none", "normalized"}}
candidates = {}
for shard in (0, 1):
    for path in sorted((ROOT / f"cache/repair/{shard}").glob("*.parquet")):
        data = pq.read_table(path).to_pylist()
        if data and data[0]["sample_id"] in wanted:
            for row in data:
                if row["method"] in {"none", "normalized"}:
                    candidates[row["sample_id"], row["method"], row["sample"]] = row
examples = {row["example"] for row in candidates.values()
            if row["method"] == "normalized" and row["example"]}
archive = {}
for batch in pq.ParquetFile(ROOT / "data/processed/public/records.parquet").iter_batches(
        columns=["sample_id", "buggy_code", "fixed_code", "language", "benchmark_subtype"], batch_size=4096):
    for row in batch.to_pylist():
        if row["sample_id"] in examples:
            archive[row["sample_id"]] = row
manifest = []
for ordinal, case in enumerate(cases, 1):
    sid = case["sample_id"]
    directory = OUT / f"case_{ordinal:03d}"
    directory.mkdir(exist_ok=True)
    source_files = {"target_buggy.source.txt": tasks[sid]["buggy"],
                    "target_tests.txt": tasks[sid]["tests"],
                    "target_specification.txt": tasks[sid]["specification"]}
    example_id = None
    outcome_rows = []
    for method in ("none", "normalized"):
        for sample in range(5):
            key = (sid, method, sample)
            candidate, outcome = candidates[key], outcomes[key]
            source_files[f"{method}_{sample}.source.txt"] = candidate["code"]
            if method == "normalized":
                example_id = candidate["example"]
            outcome_rows.append(dict(method=method, sample=sample, status=outcome["status"],
                                     prompt_tokens=candidate["prompt_tokens"], output_tokens=candidate["tokens"],
                                     example_id=candidate["example"]))
    if example_id:
        source_files["retrieved_buggy.source.txt"] = archive[example_id]["buggy_code"]
        source_files["retrieved_fixed.source.txt"] = archive[example_id]["fixed_code"]
    digests = {}
    for name, contents in source_files.items():
        path = directory / name
        path.write_text(contents or "")
        digests[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    (directory / "candidate_outcomes.json").write_text(json.dumps(outcome_rows, indent=2) + "\n")
    manifest.append(dict(case_id=case["case_id"], sample_id=sid, stratum=case["stratum"],
                         example_id=example_id, directory=str(directory.relative_to(ROOT)), hashes=digests))
with (OUT / "manifest.jsonl").open("w") as handle:
    for row in manifest:
        handle.write(json.dumps(row) + "\n")
print(f"exported {len(manifest)} actual repair cases with 10 candidates each")
