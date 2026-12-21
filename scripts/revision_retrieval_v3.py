"""Replay and rerun native cross-language retrieval after extractor correction."""

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from sklearn.preprocessing import normalize

from repairprint.experiments import audit, dense, matrix, rank_metrics, split
from repairprint.representation import FAMILIES
from repairprint.representation_v3 import VERSION


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/revision_v3/retrieval_corrected"


def write(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


records = pq.read_table(ROOT / "data/processed/public/records.parquet",
                        columns=["sample_id", "dataset_id", "language", "source_hash", "split_group_id",
                                 "benchmark_subtype", "problem_id", "normalized_source_hash", "pair_hash"]).to_pylist()
old = pq.read_table(ROOT / "data/processed_v2/public/features.parquet",
                    columns=["sample_id", "normalized"]).to_pylist()
feature_path = ROOT / "data/processed_v3/public/features.parquet"
corrected = pq.read_table(feature_path, columns=["sample_id", "normalized"]).to_pylist()
if [r["sample_id"] for r in records] != [r["sample_id"] for r in old] or [r["sample_id"] for r in records] != [r["sample_id"] for r in corrected]:
    raise AssertionError("feature identities differ")
old_static = matrix(old, list(FAMILIES), "normalized")
new_static = matrix(corrected, list(FAMILIES), "normalized")
with (ROOT / "results/revision_v2/retrieval_corrected/per_query.csv").open(newline="") as handle:
    frozen = {(r["dataset"], r["query"]): r for r in csv.DictReader(handle) if r["method"] == "normalized"}
results, coverage = [], Counter()
replay_max_error = 0.0
changed_queries = Counter()
for source, label in (("debugbench", "benchmark_subtype"), ("quixbugs", "problem_id")):
    population = np.asarray([i for i, row in enumerate(records) if row["dataset_id"] == source and row[label]])
    if source == "debugbench":
        train, test = split([records[i]["split_group_id"] for i in population], 42)
        archive, queries, fitting = population[train], population[test], population[train]
    else:
        archive = queries = population
        excluded = {records[j]["split_group_id"] for j in queries}
        fitting = np.asarray([i for i, row in enumerate(records)
                              if row["dataset_id"] == "debugbench" and row["split_group_id"] not in excluded])
    audit(records, fitting, queries)
    _, old_fingerprint = dense(old_static[fitting], old_static)
    _, new_fingerprint = dense(new_static[fitting], new_static)
    old_fingerprint, new_fingerprint = normalize(old_fingerprint), normalize(new_fingerprint)
    for query in queries:
        record = records[query]
        pool = np.asarray([i for i in archive if records[i]["language"] != record["language"]
                           and records[i]["source_hash"] != record["source_hash"]], dtype=int)
        relevant = np.asarray([records[i][label] == record[label] for i in pool])
        coverage[source, "total"] += 1
        if not relevant.any():
            coverage[source, "zero_relevant"] += 1
            continue
        before = rank_metrics(old_fingerprint[pool] @ old_fingerprint[query], relevant)
        after = rank_metrics(new_fingerprint[pool] @ new_fingerprint[query], relevant)
        reference = frozen[source, record["sample_id"]]
        for metric in ("rr", "ap", "recall_at_1", "recall_at_5", "recall_at_10"):
            replay_max_error = max(replay_max_error, abs(before[metric] - float(reference[metric])))
            if abs(after[metric] - before[metric]) > 1e-12:
                changed_queries[source] += 1
        results.append(dict(dataset=source, query=record["sample_id"], group=record["split_group_id"],
                            method="normalized", n_gallery=len(pool), n_relevant=int(relevant.sum()), **after))
if replay_max_error > 1e-10:
    raise AssertionError(f"frozen retrieval failed replay: {replay_max_error}")
OUT.mkdir(parents=True, exist_ok=True)
write(OUT / "per_query.csv", results)
grouped = defaultdict(list)
for row in results:
    grouped[row["dataset"]].append(row)
summary = [dict(dataset=source, method="normalized", eligible_queries=len(items),
                total_queries=coverage[source, "total"], zero_relevant=coverage[source, "zero_relevant"],
                **{key: float(np.mean([item[key] for item in items]))
                   for key in ("ap", "rr", "recall_at_1", "recall_at_5", "recall_at_10")})
           for source, items in sorted(grouped.items())]
write(OUT / "summary.csv", summary)
receipt = dict(extractor=VERSION, feature_file=str(feature_path.relative_to(ROOT)),
               feature_sha256=hashlib.sha256(feature_path.read_bytes()).hexdigest(),
               replay_max_error=replay_max_error, evaluated_queries=len(results),
               changed_metric_cells=dict(changed_queries))
(OUT / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
print(json.dumps(receipt, indent=2), flush=True)
