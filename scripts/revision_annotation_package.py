"""Prepare 400 real-program extractor annotation forms; leave labels blank."""

from collections import defaultdict
import csv
import hashlib
from pathlib import Path
import random

import pyarrow.parquet as pq

from repairprint.representation import FAMILIES, LANGUAGES, REQUIRES


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "annotation/extractor_v2"
PROGRAMS = OUT / "programs"
PROGRAMS.mkdir(parents=True, exist_ok=True)
rng = random.Random(20261208)
selected = []


def take(cohort, dataset, target):
    buckets = defaultdict(list)
    file = pq.ParquetFile(ROOT / f"data/processed/{cohort}/records.parquet")
    for batch in file.iter_batches(columns=["sample_id", "dataset_id", "language", "buggy_code",
                                            "benchmark_category", "execution_status", "problem_id"], batch_size=4096):
        for row in batch.to_pylist():
            if row["dataset_id"] == dataset and row["buggy_code"]:
                label = row["benchmark_category"] if dataset == "debugbench" else row["execution_status"]
                if label:
                    buckets[row["language"], label].append(row)
    for rows in buckets.values():
        rng.shuffle(rows)
    chosen = []
    while len(chosen) < target and any(buckets.values()):
        for key in sorted(buckets):
            if buckets[key] and len(chosen) < target:
                chosen.append(buckets[key].pop())
    return chosen


selected += take("public", "debugbench", 200)
selected += take("codenet", "codenet", 200)
if len(selected) != 400:
    raise AssertionError("annotation sample underfilled")
manifest = []
form = []
for row in selected:
    name = row["sample_id"].replace("/", "__") + ".source.txt"
    path = PROGRAMS / name
    path.write_text(row["buggy_code"])
    manifest.append(dict(sample_id=row["sample_id"], dataset=row["dataset_id"], language=row["language"],
                         native_label=row["benchmark_category"] or row["execution_status"],
                         task=row["problem_id"], source_path=str(path.relative_to(ROOT)),
                         source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                         selection_seed=20261208, annotation_status="pending_human"))
    for coordinate in FAMILIES:
        if row["language"] in REQUIRES.get(coordinate, LANGUAGES):
            form.append(dict(sample_id=row["sample_id"], coordinate=coordinate, family=FAMILIES[coordinate],
                             annotator_id="", count="", spans_byte_offsets="", uncertain="", notes=""))
for filename, rows in (("sample_manifest.csv", manifest), ("blank_annotation_form.csv", form)):
    with (OUT / filename).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
print(f"400 real programs and {len(form)} supported coordinate forms prepared; no annotations supplied")
