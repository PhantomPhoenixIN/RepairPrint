"""Replay normalized repair examples and test selection changes under v2 vectors."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, normalize

from repairprint.representation_v3 import VERSION


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/revision_v3/repair_selection_corrected"


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def cache_examples(directory):
    found = {}
    for file in (ROOT / directory).glob("*/*.parquet"):
        rows = pq.read_table(file, columns=["sample_id", "method", "sample", "example"]).to_pylist()
        selected = [row for row in rows if row["method"] == "normalized" and row["sample"] == 0]
        if len(selected) != 1 or selected[0]["sample_id"] in found:
            raise AssertionError(f"invalid normalized cache {file}")
        found[selected[0]["sample_id"]] = selected[0]["example"]
    return found


records = pq.read_table(ROOT / "data/processed/public/records.parquet").to_pylist()
old = pq.read_table(ROOT / "data/processed_v2/public/features.parquet", columns=["sample_id", "normalized"]).to_pylist()
new_path = ROOT / "data/processed_v3/public/features.parquet"
new = pq.read_table(new_path, columns=["sample_id", "normalized"]).to_pylist()
if not ([r["sample_id"] for r in records] == [r["sample_id"] for r in old] == [r["sample_id"] for r in new]):
    raise AssertionError("public records and feature identities differ")
old_features = {row["sample_id"]: row["normalized"] for row in old}
new_features = {row["sample_id"]: row["normalized"] for row in new}
grouped_queries = {row["sample_id"]: row for row in records if row["dataset_id"] == "humanevalfix"}
archive = [row for row in records if row["dataset_id"] == "debugbench" and row["fixed_code"]
           and row["buggy_code"] != row["fixed_code"]
           and len(row["fixed_code"]) + len(row["buggy_code"]) < 12000]


def design(features):
    raw = np.asarray([[float(value) if value is not None else np.nan
                       for value in features[row["sample_id"]].values()] for row in archive])
    impute = SimpleImputer(strategy="median", keep_empty_features=True)
    scale = StandardScaler()
    indexed = normalize(scale.fit_transform(impute.fit_transform(raw)))
    return impute, scale, indexed


old_impute, old_scale, old_archive = design(old_features)
new_impute, new_scale, new_archive = design(new_features)
if len(archive) != len(old_archive) or old_archive.shape != new_archive.shape:
    raise AssertionError("archive population changed")
python_queries = [row for row in pq.read_table(ROOT / "data/processed/repair/verified.parquet").to_pylist()
                  if row["eligible"]]
validated = {row["sample_id"] for line in (ROOT / "results/revision_v2/benchmark/validation.jsonl").read_text().splitlines()
             if (row := json.loads(line))["eligible"]}
multilingual = [dict(sample_id=row["sample_id"], language=row["language"], buggy=row["buggy_code"])
                for row in records if row["sample_id"] in validated]
baseline = {(r["cohort"], r["sample_id"]): r["v2_example"] for r in csv.DictReader(
    (ROOT / "results/revision_v2/repair_selection_corrected/per_query.csv").open(newline=""))}
caches = {"python_qwen": cache_examples("cache/repair"),
          "multilingual_qwen": cache_examples("cache/revision_v2/repair"),
          "python_deepseek": cache_examples("cache/revision_v2/repair_deepseek")}
rows = []
for cohort, queries, cache in (("python_qwen", python_queries, caches["python_qwen"]),
                               ("multilingual_qwen", multilingual, caches["multilingual_qwen"]),
                               ("python_deepseek", python_queries, caches["python_deepseek"])):
    for query in queries:
        template = grouped_queries[query["sample_id"]]
        eligible = np.asarray([i for i, item in enumerate(archive)
                               if item["language"] != query["language"]
                               and item["split_group_id"] != template["split_group_id"]
                               and digest(query["buggy"]) not in (item["source_hash"], item["fixed_hash"])
                               and (not template["normalized_source_hash"] or
                                    item["normalized_source_hash"] != template["normalized_source_hash"])], dtype=int)
        if not len(eligible):
            raise AssertionError("empty archive after query exclusions")
        selections = []
        for features, impute, scale, indexed in ((old_features, old_impute, old_scale, old_archive),
                                                  (new_features, new_impute, new_scale, new_archive)):
            vector = np.asarray([[value if value is not None else np.nan
                                  for value in features[query["sample_id"]].values()]])
            fingerprint = normalize(scale.transform(impute.transform(vector)))[0]
            chosen = int(eligible[np.argmax(indexed[eligible] @ fingerprint)])
            selections.append(archive[chosen]["sample_id"])
        before, after = selections
        if baseline.get((cohort, query["sample_id"])) != before:
            raise AssertionError(f"frozen example did not replay: {cohort}/{query['sample_id']}")
        rows.append(dict(extractor=VERSION, cohort=cohort, sample_id=query["sample_id"],
                         language=query["language"], v2_example=before, v3_example=after,
                         changed=int(before != after)))
    if set(cache) != {row["sample_id"] for row in queries}:
        raise AssertionError(f"cache/query population mismatch for {cohort}")
OUT.mkdir(parents=True, exist_ok=True)
with (OUT / "per_query.csv").open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
summary = {cohort: {"queries": sum(row["cohort"] == cohort for row in rows),
                    "changed_normalized_examples": sum(row["cohort"] == cohort and row["changed"] for row in rows)}
           for cohort in caches}
(OUT / "receipt.json").write_text(json.dumps(dict(extractor=VERSION, feature_sha256=hashlib.sha256(new_path.read_bytes()).hexdigest(),
                                                   summary=summary), indent=2) + "\n")
print(json.dumps(summary, indent=2))
