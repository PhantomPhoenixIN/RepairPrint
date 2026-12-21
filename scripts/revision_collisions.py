"""Empirical bucket limits for the original 70 and first-seed selected vectors."""

import ast
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
import sys

import pyarrow.parquet as pq

from repairprint.representation import FAMILIES


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/revision_v2/collisions"


def selection(source, corrected=False):
    if corrected:
        path = ROOT / f"results/revision_v2/classification_corrected/{source}/selected_coordinates.csv"
        with path.open(newline="") as handle:
            return [r["coordinate"] for r in csv.DictReader(handle)
                    if r["method"] == "normalized_selected45" and r["seed"] == "42"]
    with (ROOT / f"results/{source}/feature_selection.csv").open(newline="") as handle:
        return [r["feature"] for r in csv.DictReader(handle)
                if r["method"] == "normalized" and r["protocol"] == "grouped" and r["seed"] == "42"]


def stream(file, columns):
    for batch in file.iter_batches(columns=columns, batch_size=4096):
        yield from batch.to_pylist()


def compute(cohort, source, corrected=False):
    record_file = pq.ParquetFile(ROOT / f"data/processed/{cohort}/records.parquet")
    feature_root = "data/processed_v2" if corrected else "data/processed"
    feature_file = pq.ParquetFile(ROOT / feature_root / cohort / "features.parquet")
    fields = ("sample_id", "dataset_id", "benchmark_category", "execution_status", "repair_available", "specification", "language", "split_group_id")
    keys = {"full70": sorted(FAMILIES), "selected45": selection(source, corrected)}
    if len(keys["full70"]) != 70:
        raise AssertionError("unexpected feature count")
    buckets = {k: defaultdict(lambda: {"labels": Counter(), "languages": Counter(), "groups": Counter(), "examples": []}) for k in keys}
    n = 0
    for r, f in zip(stream(record_file, list(fields)), stream(feature_file, ["sample_id", "normalized"]), strict=True):
        if r["sample_id"] != f["sample_id"]:
            raise AssertionError("unaligned feature records")
        label = r["benchmark_category"] if source == "debugbench" else r["execution_status"]
        if r["dataset_id"] != source or not label or (source == "debugbench" and not (r["repair_available"] and r["specification"])):
            continue
        values = f["normalized"] if isinstance(f["normalized"], dict) else ast.literal_eval(f["normalized"])
        n += 1
        for name, columns in keys.items():
            b = buckets[name][tuple(values[c] for c in columns)]
            b["labels"][label] += 1
            b["languages"][r["language"]] += 1
            b["groups"][r["split_group_id"]] += 1
            if len(b["examples"]) < 8 and label not in {e[1] for e in b["examples"]}:
                b["examples"].append((r["sample_id"], label, r["language"], r["split_group_id"]))
    rows, witnesses = [], []
    for name, groups in buckets.items():
        total_max = sum(max(b["labels"].values()) for b in groups.values())
        conditional_entropy = 0.0
        mixed = collision = mixed_programs = collision_programs = 0
        for vector, b in groups.items():
            size = sum(b["labels"].values())
            if size > 1:
                collision += 1
                collision_programs += size
            if len(b["labels"]) > 1:
                mixed += 1
                mixed_programs += size
                if len(witnesses) < 200:
                    witnesses.append({"dataset": source, "representation": name, "bucket_size": size,
                                      "labels": dict(b["labels"]), "languages": dict(b["languages"]),
                                      "n_tasks": len(b["groups"]), "examples": b["examples"]})
            conditional_entropy += size * -sum((v / size) * math.log2(v / size) for v in b["labels"].values()) / n
        rows.append({"dataset": source, "representation": name, "n": n, "coordinates": len(keys[name]),
                     "buckets": len(groups), "unique_vector_fraction": len(groups) / n,
                     "collision_buckets": collision, "collision_program_fraction": collision_programs / n,
                     "mixed_label_buckets": mixed, "mixed_label_program_fraction": mixed_programs / n,
                     "empirical_oracle_accuracy": total_max / n, "empirical_min_error": 1 - total_max / n,
                     "conditional_label_entropy_bits": conditional_entropy})
    return rows, witnesses


def main():
    corrected = "--corrected" in sys.argv
    output = ROOT / ("results/revision_v2/collisions_corrected" if corrected else "results/revision_v2/collisions")
    output.mkdir(parents=True, exist_ok=True)
    all_rows, all_witnesses = [], []
    for cohort, source in (("public", "debugbench"), ("codenet", "codenet")):
        rows, witnesses = compute(cohort, source, corrected)
        all_rows += rows
        all_witnesses += witnesses
        print(source, json.dumps(rows), flush=True)
    with (output / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    with (output / "mixed_bucket_examples.jsonl").open("w") as handle:
        for row in all_witnesses:
            handle.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
