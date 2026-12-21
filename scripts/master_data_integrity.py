"""Independent raw digest, alias, component and native-population audit."""
from collections import Counter, defaultdict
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

import numpy as np
import pyarrow.parquet as pq
from repairprint.experiments import audit, split
from master_research_audit import digest, save_csv, save_json

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/master_20261221/03_data_integrity/record_audit"
LOG = logging.getLogger("RepairPrint_integrity")
SEEDS = (42, 123, 2026, 3407, 7777)


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    run_lock = (OUT / "run.lock").open("a+")
    fcntl.flock(run_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    logdir = ROOT / "logs/master_20261221"
    logdir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s pid=%(process)d %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(logdir / "data_integrity.log")])
    start = time.monotonic()
    distributions, component_rows, alias_rows, mismatch_rows, split_rows = [], [], [], [], []
    global_aliases = defaultdict(lambda: Counter())
    metadata_fields = ["sample_id", "dataset_id", "dataset_version", "language", "problem_id", "project_id", "author_group_id", "trajectory_id",
        "generator_id", "generator_family", "timestamp", "defect_origin", "benchmark_category", "benchmark_subtype", "execution_status",
        "source_hash", "fixed_hash", "normalized_source_hash", "pair_hash", "split_group_id", "license", "repair_available"]
    for cohort in ("public", "codenet"):
        path = ROOT / f"data/processed/{cohort}/records.parquet"
        aliases = defaultdict(lambda: Counter())
        alias_examples = defaultdict(list)
        components = defaultdict(lambda: {"rows": 0, "languages": Counter(), "datasets": Counter(), "labels": Counter(), "problems": set()})
        counts = defaultdict(Counter)
        metadata = []
        for batch in pq.ParquetFile(path).iter_batches(columns=metadata_fields + ["buggy_code", "fixed_code", "specification"], batch_size=2048):
            for row in batch.to_pylist():
                sample = row["sample_id"]
                group = row["split_group_id"]
                before = sha(row["buggy_code"])
                after = sha(row["fixed_code"]) if row["fixed_code"] else None
                pair = sha(before + after) if after else None
                for key, expected in (("source_hash", before), ("fixed_hash", after), ("pair_hash", pair)):
                    if row[key] != expected:
                        mismatch_rows.append(dict(cohort=cohort, sample_id=sample, field=key, recorded=row[key], recomputed=expected))
                component = components[group]
                component["rows"] += 1
                component["languages"][row["language"]] += 1
                component["datasets"][row["dataset_id"]] += 1
                component["labels"][row["benchmark_category"] or row["execution_status"] or "MISSING"] += 1
                component["problems"].add(row["problem_id"])
                for kind, value in (("raw_source_or_fixed", before), ("raw_source_or_fixed", after),
                                    ("normalized_source", row["normalized_source_hash"]), ("pair", pair),
                                    ("problem", row["problem_id"]), ("trajectory", row["trajectory_id"]),
                                    ("specification_exact", sha(row["specification"]) if row["specification"] else None)):
                    if value:
                        aliases[kind, value][group] += 1
                        global_aliases[kind, value][cohort] += 1
                        if len(alias_examples[kind, value]) < 3:
                            alias_examples[kind, value].append(sample)
                for key in ("dataset_id", "language", "dataset_version", "project_id", "author_group_id", "trajectory_id", "generator_id", "generator_family",
                            "defect_origin", "benchmark_category", "benchmark_subtype", "execution_status", "license", "timestamp"):
                    counts[key][str(row[key]) if row[key] is not None else "MISSING"] += 1
                metadata.append({key: row[key] for key in metadata_fields})
            if len(metadata) % 20000 < 2048:
                LOG.info("cohort=%s checked_rows=%d", cohort, len(metadata))
        for key, values in counts.items():
            distributions.extend(dict(cohort=cohort, field=key, value=value, records=count) for value, count in sorted(values.items()))
        for group, value in sorted(components.items()):
            component_rows.append(dict(cohort=cohort, component=group, records=value["rows"], problems=len(value["problems"]),
                 languages=json.dumps(value["languages"], sort_keys=True), datasets=json.dumps(value["datasets"], sort_keys=True),
                 native_labels=json.dumps(value["labels"], sort_keys=True)))
        for (kind, value), groups in aliases.items():
            if sum(groups.values()) > 1:
                alias_rows.append(dict(cohort=cohort, alias_kind=kind, alias=value, occurrences=sum(groups.values()), components=len(groups),
                    crosses_components=int(len(groups)>1), examples=json.dumps(alias_examples[kind, value]), groups=json.dumps(groups, sort_keys=True)))
        selected = [r for r in metadata if (cohort == "public" and r["dataset_id"] == "debugbench" and r["benchmark_category"] and r["repair_available"])
                    or (cohort == "codenet" and r["dataset_id"] == "codenet" and r["execution_status"])]
        # Match the additional DebugBench specification criterion without retaining source strings.
        if cohort == "public":
            present = {}
            for batch in pq.ParquetFile(path).iter_batches(columns=["sample_id", "specification"]):
                present.update((r["sample_id"], bool(r["specification"])) for r in batch.to_pylist())
            selected = [r for r in selected if present[r["sample_id"]]]
        groups = np.array([r["split_group_id"] for r in selected])
        for seed in SEEDS:
            train, test = split(groups, seed)
            audit(selected, train, test)
            # Source-to-fixed alias crossings receive a separate direct test.
            train_exact = {selected[i][key] for i in train for key in ("source_hash", "fixed_hash") if selected[i][key]}
            test_exact = {selected[i][key] for i in test for key in ("source_hash", "fixed_hash") if selected[i][key]}
            shared = train_exact & test_exact
            split_rows.append(dict(cohort=cohort, seed=seed, training_rows=len(train), test_rows=len(test),
                                   grouped_keys_pass=True, raw_source_or_fixed_overlap=len(shared)))
            if shared:
                raise RuntimeError("Source/fixed alias crosses the primary split")
    cross = [dict(alias_kind=kind, alias=value, cohort_counts=json.dumps(counts, sort_keys=True))
             for (kind, value), counts in global_aliases.items() if len(counts)>1]
    save_csv(OUT / "population_distributions.csv", distributions)
    save_csv(OUT / "component_statistics.csv", component_rows)
    save_csv(OUT / "repeated_aliases.csv", alias_rows)
    save_csv(OUT / "digest_mismatches.csv", mismatch_rows, ["cohort", "sample_id", "field", "recorded", "recomputed"])
    save_csv(OUT / "split_audit.csv", split_rows)
    save_csv(OUT / "cross_cohort_aliases.csv", cross, ["alias_kind", "alias", "cohort_counts"])
    usage = resource.getrusage(resource.RUSAGE_SELF)
    save_json(OUT / "summary.json", dict(status="Completed" if not mismatch_rows else "Failed", raw_digest_mismatches=len(mismatch_rows),
              split_checks=len(split_rows), cross_cohort_aliases=len(cross),
              components={cohort:sum(row["cohort"]==cohort for row in component_rows) for cohort in ("public","codenet")},
              largest_component={cohort:max(row["records"] for row in component_rows if row["cohort"]==cohort) for cohort in ("public","codenet")},
              alias_crossings_by_kind=dict(Counter(r["alias_kind"] for r in alias_rows if r["crosses_components"])),
              wall_seconds=time.monotonic()-start, cpu_seconds=usage.ru_utime+usage.ru_stime, peak_rss_kib=usage.ru_maxrss,
              gpu_hours=0, generated_tokens=0, completed_utc=datetime.now(timezone.utc).isoformat(), pbs_job_id=os.getenv("PBS_JOBID"),
              scope="Existing raw/fixed/pair digests, recorded normalized aliases, component/native metadata and primary split checks only",
              open="New CodeNet near-duplicate verification, normalized fixed-source re-extraction, author/project/trajectory equivalence and pretrained contamination are not established"))
    if mismatch_rows:
        raise RuntimeError("Recorded source digests do not match stored source")
    LOG.info("RUN_STATUS=SUCCESS")


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        LOG.exception("RUN_STATUS=FAILED")
        raise
