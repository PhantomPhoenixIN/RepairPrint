"""Rebuild versioned feature matrices from frozen records with corrected extractor."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from repairprint.representation import retrospective
from repairprint.representation_v2 import VERSION, extract


ROOT = Path(__file__).resolve().parents[1]
CORRECTED = {"literal_null", "yield"}


def run(cohort):
    source = ROOT / "data/processed" / cohort
    output = ROOT / "data/processed_v2" / cohort
    output.mkdir(parents=True, exist_ok=True)
    old_file = source / "features.parquet"
    record_file = source / "records.parquet"
    old = pq.read_table(old_file).to_pylist()
    schema = pq.ParquetFile(old_file).schema_arrow
    target = output / "features.parquet"
    temporary = output / "features.parquet.tmp"
    counts = Counter()
    offset = 0
    with pq.ParquetWriter(temporary, schema=schema, compression="zstd") as writer:
        for batch in pq.ParquetFile(record_file).iter_batches(
                columns=["sample_id", "language", "buggy_code", "fixed_code", "normalized_source_hash"],
                batch_size=512):
            rows = []
            for record in batch.to_pylist():
                original = old[offset]
                offset += 1
                if record["sample_id"] != original["sample_id"]:
                    raise AssertionError("record and feature order mismatch")
                values, tokens, normalized, raw, _ = extract(record["buggy_code"], record["language"])
                if tokens != original["tokens"] or raw != json.loads(original["raw"]):
                    raise AssertionError(f"non-target extraction changed for {record['sample_id']}")
                original_hash = hashlib.sha256(json.dumps(normalized).encode()).hexdigest() if normalized else None
                if original_hash != record["normalized_source_hash"]:
                    raise AssertionError(f"split alias changed for {record['sample_id']}")
                changed = {key for key in values if values[key] != original["normalized"][key]}
                if not changed <= CORRECTED:
                    raise AssertionError(f"unexpected coordinate change {record['sample_id']}: {changed}")
                for key in changed:
                    counts[f"buggy_{key}_rows"] += 1
                original["normalized"] = values
                if record["fixed_code"]:
                    fixed, _, _, _, _ = extract(record["fixed_code"], record["language"])
                    delta = retrospective(values, fixed)
                    if original["delta"] is not None:
                        delta_changed = {key for key in delta if delta[key] != original["delta"][key]}
                        if not delta_changed <= CORRECTED:
                            raise AssertionError(f"unexpected delta change {record['sample_id']}: {delta_changed}")
                        for key in delta_changed:
                            counts[f"delta_{key}_rows"] += 1
                    original["delta"] = delta
                rows.append(original)
            writer.write_table(pa.Table.from_pylist(rows, schema=schema))
            if offset % 10240 < 512:
                print(cohort, offset, flush=True)
    if offset != len(old):
        raise AssertionError("feature row count changed")
    temporary.replace(target)
    receipt = dict(extractor_version=VERSION, source_records=str(record_file.relative_to(ROOT)),
                   frozen_features=str(old_file.relative_to(ROOT)), rows=offset, changed=dict(counts),
                   frozen_extractor_sha256=hashlib.sha256((ROOT / "src/repairprint/representation.py").read_bytes()).hexdigest(),
                   corrected_extractor_sha256=hashlib.sha256((ROOT / "src/repairprint/representation_v2.py").read_bytes()).hexdigest(),
                   features_sha256=hashlib.sha256(target.read_bytes()).hexdigest())
    (output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cohort", choices=("public", "codenet"))
    run(parser.parse_args().cohort)
