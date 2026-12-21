"""Rebuild v3 named features while retaining frozen records and lexical columns."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from repairprint.representation import retrospective
from repairprint.representation_v3 import VERSION, extract


ROOT = Path(__file__).resolve().parents[1]


def run(cohort):
    source = ROOT / "data/processed" / cohort
    previous = ROOT / "data/processed_v2" / cohort / "features.parquet"
    output = ROOT / "data/processed_v3" / cohort
    output.mkdir(parents=True, exist_ok=True)
    old_file = pq.ParquetFile(previous)
    record_file = source / "records.parquet"
    target = output / "features.parquet"
    temporary = output / "features.parquet.tmp"
    counts = Counter()
    offset = 0
    old_batches = old_file.iter_batches(batch_size=512)
    record_batches = pq.ParquetFile(record_file).iter_batches(
        columns=["sample_id", "language", "buggy_code", "fixed_code"], batch_size=512)
    with pq.ParquetWriter(temporary, schema=old_file.schema_arrow, compression="zstd") as writer:
        for old_batch, record_batch in zip(old_batches, record_batches, strict=True):
            old_rows = old_batch.to_pylist()
            records = record_batch.to_pylist()
            if len(old_rows) != len(records):
                raise AssertionError("record and feature batch size mismatch")
            for original, record in zip(old_rows, records):
                if record["sample_id"] != original["sample_id"]:
                    raise AssertionError("record and feature order mismatch")
                if not record["buggy_code"]:
                    raise AssertionError("missing source " + record["sample_id"])
                values = extract(record["buggy_code"], record["language"])[0]
                changed = {key for key in values if values[key] != original["normalized"][key]}
                if changed and record["language"] != "python":
                    raise AssertionError("non-Python coordinate change: " + record["sample_id"])
                if changed:
                    counts["buggy_changed_rows"] += 1
                    for key in changed:
                        counts["buggy_" + key] += 1
                original["normalized"] = values
                if record["fixed_code"]:
                    fixed = extract(record["fixed_code"], record["language"])[0]
                    delta = retrospective(values, fixed)
                    if original["delta"] is not None:
                        delta_changed = {key for key in delta if delta[key] != original["delta"][key]}
                        if delta_changed:
                            counts["delta_changed_rows"] += 1
                            for key in delta_changed:
                                counts["delta_" + key] += 1
                    original["delta"] = delta
                offset += 1
            writer.write_table(pa.Table.from_pylist(old_rows, schema=old_file.schema_arrow))
            if offset % 10000 < 512:
                print(cohort, offset, flush=True)
    if offset != old_file.metadata.num_rows:
        raise AssertionError("feature row count mismatch")
    temporary.replace(target)
    receipt = dict(extractor_version=VERSION, rows=offset, changed=dict(counts),
                   previous_features=str(previous.relative_to(ROOT)),
                   frozen_lexical_columns=True,
                   v3_core_sha256=hashlib.sha256((ROOT / "src/repairprint/representation_v3_core.py").read_bytes()).hexdigest(),
                   v3_wrapper_sha256=hashlib.sha256((ROOT / "src/repairprint/representation_v3.py").read_bytes()).hexdigest(),
                   features_sha256=hashlib.sha256(target.read_bytes()).hexdigest())
    (output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("cohort", choices=("public", "codenet"))
    run(cli.parse_args().cohort)
