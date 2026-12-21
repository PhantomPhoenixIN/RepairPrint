"""Resumable chunked feature rebuild for the separately versioned numeric fix."""
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import logging
import os
from pathlib import Path
import resource
import sys
import time

import pyarrow as pa
import pyarrow.parquet as pq
from repairprint.representation import retrospective
from repairprint.representation_v4 import VERSION, extract
from master_research_audit import digest, save_json, save_csv

ROOT = Path(__file__).resolve().parents[1]
LOG = logging.getLogger("RepairPrint_v4_rebuild")


def run(cohort):
    source = ROOT / f"data/processed/{cohort}/records.parquet"
    old = ROOT / f"data/processed_v3/{cohort}/features.parquet"
    out = ROOT / f"data/processed_v4/{cohort}"
    out.mkdir(parents=True, exist_ok=True)
    run_lock = (out / "run.lock").open("a+")
    fcntl.flock(run_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    feature_path = out / "features.parquet"
    current_config = dict(extractor=VERSION, source_sha256=digest(source), previous_features_sha256=digest(old),
                          implementation_sha256=digest(ROOT / "src/repairprint/representation_v4.py"), batch_size=512)
    receipt_path = out / "receipt.json"
    if receipt_path.exists():
        receipt = json.loads(receipt_path.read_text())
        if receipt["config"] == current_config and feature_path.exists() and receipt["features_sha256"] == digest(feature_path):
            LOG.info("Validated completed %s cache; skipping", cohort)
            return
        raise RuntimeError("Existing v4 cache differs; use new version/output root")
    parts = out / "chunks"
    parts.mkdir(exist_ok=True)
    config_file = out / "configuration.json"
    if config_file.exists() and json.loads(config_file.read_text()) != current_config:
        raise RuntimeError("Checkpointed input/source configuration changed")
    save_json(config_file, current_config)
    previous = pq.ParquetFile(old)
    all_changes, offset = [], 0
    for index, (old_batch, record_batch) in enumerate(zip(previous.iter_batches(batch_size=512),
            pq.ParquetFile(source).iter_batches(columns=["sample_id", "language", "buggy_code", "fixed_code"], batch_size=512), strict=True)):
        part = parts / f"{index:06d}.parquet"
        marker = parts / f"{index:06d}.json"
        if marker.exists():
            saved = json.loads(marker.read_text())
            if saved["part_sha256"] != digest(part) or saved["rows"] != record_batch.num_rows:
                raise RuntimeError("Invalid chunk checkpoint")
            all_changes.extend(saved["changes"])
            offset += saved["rows"]
            continue
        original_rows, records = old_batch.to_pylist(), record_batch.to_pylist()
        if len(original_rows) != len(records):
            raise RuntimeError("Mismatched batch sizes")
        changes = []
        for row, record in zip(original_rows, records, strict=True):
            if row["sample_id"] != record["sample_id"]:
                raise RuntimeError("Record-feature identity mismatch")
            values = extract(record["buggy_code"], record["language"])[0]
            changed = [key for key in values if values[key] != row["normalized"][key]]
            if changed and (record["language"] != "java" or changed != ["literal_number"]):
                raise RuntimeError(f"Unexpected v4 change {record['sample_id']} {changed}")
            if changed:
                changes.append(dict(sample_id=record["sample_id"], language=record["language"], coordinate="literal_number",
                                    previous=row["normalized"]["literal_number"], corrected=values["literal_number"], source="buggy"))
            row["normalized"] = values
            if record["fixed_code"]:
                delta = retrospective(values, extract(record["fixed_code"], record["language"])[0])
                if row["delta"] != delta:
                    changes.append(dict(sample_id=record["sample_id"], language=record["language"], coordinate="literal_number",
                                        previous=row["delta"]["literal_number"] if row["delta"] else None, corrected=delta["literal_number"], source="delta"))
                row["delta"] = delta
        temporary = part.with_suffix(".part")
        pq.write_table(pa.Table.from_pylist(original_rows, schema=previous.schema_arrow), temporary, compression="zstd")
        os.replace(temporary, part)
        save_json(marker, dict(rows=len(records), part_sha256=digest(part), changes=changes))
        offset += len(records)
        all_changes.extend(changes)
        if index % 20 == 0:
            LOG.info("cohort=%s rows=%d changes=%d", cohort, offset, len(all_changes))
    if offset != previous.metadata.num_rows:
        raise RuntimeError("Incomplete feature population")
    temporary = feature_path.with_suffix(".part")
    with pq.ParquetWriter(temporary, schema=previous.schema_arrow, compression="zstd") as writer:
        for part in sorted(parts.glob("*.parquet")):
            writer.write_table(pq.read_table(part))
    if pq.ParquetFile(temporary).metadata.num_rows != offset:
        raise RuntimeError("Combined cache failed validation")
    os.replace(temporary, feature_path)
    save_csv(out / "changed_coordinates.csv", all_changes,
             ["sample_id", "language", "coordinate", "previous", "corrected", "source"])
    save_json(receipt_path, dict(extractor_version=VERSION, config=current_config, rows=offset,
              changed_buggy_rows=sum(row["source"] == "buggy" for row in all_changes),
              changed_delta_rows=sum(row["source"] == "delta" for row in all_changes),
              features_sha256=digest(feature_path), status="Completed",
              completed_utc=datetime.now(timezone.utc).isoformat(), pbs_job_id=os.getenv("PBS_JOBID")))
    LOG.info("cohort=%s rows=%d changes=%d rebuild complete", cohort, offset, len(all_changes))


def main():
    logdir = ROOT / "logs/master_20261221"
    logdir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s pid=%(process)d %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(logdir / "v4_rebuild.log")])
    start = time.monotonic()
    LOG.info("python=%s PBS_JOBID=%s extractor=%s argv=%s", sys.executable, os.getenv("PBS_JOBID"), VERSION, sys.argv)
    for cohort in ("public", "codenet"):
        run(cohort)
    usage = resource.getrusage(resource.RUSAGE_SELF)
    save_json(ROOT / "results/master_20261221/02_extractor_validation/v4_rebuild_receipt.json",
              dict(status="Completed", wall_seconds=time.monotonic()-start, cpu_seconds=usage.ru_utime+usage.ru_stime,
                   peak_host_rss_kib=usage.ru_maxrss, gpu_hours=0, generated_tokens=0, extractor=VERSION,
                   pbs_job_id=os.getenv("PBS_JOBID"), limitation="Feature rebuild only; downstream propagation remains required"))
    LOG.info("RUN_STATUS=SUCCESS")


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        LOG.exception("RUN_STATUS=FAILED")
        raise
