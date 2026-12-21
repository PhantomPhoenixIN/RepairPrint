"""Export the sampled real collision pairs without executing untrusted source."""

import csv
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "qualitative_case_programs/real_collisions"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cases = [r for r in csv.DictReader((ROOT / "qualitative_cases.csv").open()) if r["source"] == "collision"]
    selected = {r[k] for r in cases for k in ("sample_id", "paired_sample_id")}
    records = {}
    for cohort in ("public", "codenet"):
        parquet = pq.ParquetFile(ROOT / f"data/processed/{cohort}/records.parquet")
        for batch in parquet.iter_batches(columns=["sample_id", "buggy_code", "language", "execution_status",
                                                   "benchmark_category", "problem_id", "dataset_version"], batch_size=4096):
            for row in batch.to_pylist():
                if row["sample_id"] in selected:
                    records[row["sample_id"]] = row
    if selected != set(records):
        raise AssertionError(f"missing records: {selected - set(records)}")
    manifest = []
    for number, case in enumerate(cases, 1):
        case_dir = OUT / f"case_{number:03d}"
        case_dir.mkdir(exist_ok=True)
        for role, key in (("a", "sample_id"), ("b", "paired_sample_id")):
            record = records[case[key]]
            path = case_dir / f"{role}.source.txt"
            path.write_text(record["buggy_code"])
            manifest.append({"case_id": case["case_id"], "role": role, "sample_id": case[key],
                             "path": str(path.relative_to(ROOT)), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                             "language": record["language"], "native_status": record["execution_status"] or record["benchmark_category"],
                             "task": record["problem_id"], "dataset_version": record["dataset_version"]})
    with (OUT / "manifest.jsonl").open("w") as handle:
        for row in manifest:
            handle.write(json.dumps(row) + "\n")
    print(f"exported {len(cases)} actual pairs and {len(manifest)} source files")


if __name__ == "__main__":
    main()
