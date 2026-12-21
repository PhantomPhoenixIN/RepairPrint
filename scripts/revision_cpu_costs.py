"""Repeated CPU extraction and lexical preprocessing pilot; no GPU timing claims."""

import csv
import json
import os
import platform
from pathlib import Path
import resource
import time

import numpy as np
import pyarrow.parquet as pq
from sklearn.feature_extraction.text import TfidfVectorizer

from repairprint.representation import LANGUAGES, extract

ROOT = Path(__file__).resolve().parents[1]
limit = int(os.environ.get("RP_COST_PER_LANGUAGE", "100"))
if limit < 1:
    raise ValueError("RP_COST_PER_LANGUAGE must be positive")
OUT = ROOT / ("results/revision_v2/cpu_costs" if limit == 100
              else f"results/revision_v2/cpu_costs_n{limit}")
OUT.mkdir(parents=True, exist_ok=True)
sources = {language: [] for language in LANGUAGES}
for batch in pq.ParquetFile(ROOT / "data/processed/codenet/records.parquet").iter_batches(
        columns=["sample_id", "language", "buggy_code"], batch_size=4096):
    for row in batch.to_pylist():
        language = row["language"]
        if language in sources and len(sources[language]) < limit and row["buggy_code"]:
            sources[language].append(row)
    if all(len(values) == limit for values in sources.values()):
        break
assert all(len(values) == limit for values in sources.values())
for language, records in sources.items():
    extract(records[0]["buggy_code"], language)
measurements = []
for repetition in range(3):
    for language, records in sources.items():
        started = time.perf_counter_ns()
        outputs = [extract(r["buggy_code"], language) for r in records]
        seconds = (time.perf_counter_ns() - started) / 1e9
        measurements.append(dict(repetition=repetition, language=language, method="RepairPrint+tokens+raw_AST",
                                 records=len(records), source_bytes=sum(len(r["buggy_code"].encode()) for r in records),
                                 seconds=seconds, records_per_second=len(records)/seconds,
                                 output_json_bytes=sum(len(json.dumps(out[0])) for out in outputs)))
        started = time.perf_counter_ns()
        vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=2, max_features=30000)
        matrix = vectorizer.fit_transform([r["buggy_code"] for r in records])
        seconds = (time.perf_counter_ns() - started) / 1e9
        measurements.append(dict(repetition=repetition, language=language, method="char_3to5_TFIDF_fit_transform",
                                 records=len(records), source_bytes=sum(len(r["buggy_code"].encode()) for r in records),
                                 seconds=seconds, records_per_second=len(records)/seconds,
                                 output_json_bytes=int(matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes)))
with (OUT / "per_repetition.csv").open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(measurements[0]))
    writer.writeheader()
    writer.writerows(measurements)
metadata = dict(platform=platform.platform(), python=platform.python_version(),
                cpu_count=os.cpu_count(), peak_process_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                sample=f"first {limit} CodeNet rows per language in processed order", repetitions=3,
                note="Single-process CPU pilot; extraction includes tokenization and raw AST counts; TF-IDF includes fitting")
(OUT / "environment.json").write_text(json.dumps(metadata, indent=2) + "\n")
print({language: round(float(np.median([r["records_per_second"] for r in measurements
                                       if r["language"] == language and r["method"].startswith("RepairPrint")])), 1)
       for language in LANGUAGES})
