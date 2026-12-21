"""Dimension-matched source-vector and raw-AST controls on DebugBench."""
import csv
import os
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from repairprint.experiments import audit, choose, dense, load, matrix, split
from repairprint.representation import FAMILIES

ROOT = Path(__file__).resolve().parents[1]
COHORT = os.environ.get("RP_COHORT", "debugbench")
if COHORT not in ("debugbench", "codenet"):
    raise ValueError(COHORT)
OUT = ROOT / "results/revision_v2/matched_raw_ast" / COHORT
OUT.mkdir(parents=True, exist_ok=True)
source_cohort = "public" if COHORT == "debugbench" else "codenet"
records, _ = load(source_cohort)
corrected = pq.read_table(ROOT / "data/processed_v2" / source_cohort / "features.parquet").to_pylist()
if [r["sample_id"] for r in records] != [r["sample_id"] for r in corrected]:
    raise AssertionError("corrected feature identities differ")
if COHORT == "debugbench":
    eligible = [(r, x) for r, x in zip(records, corrected) if r["dataset_id"] == "debugbench"
                and r["benchmark_category"] and r["repair_available"] and r["specification"]]
    target_key = "benchmark_category"
else:
    eligible = [(r, x) for r, x in zip(records, corrected) if r["dataset_id"] == "codenet"
                and r["execution_status"]]
    target_key = "execution_status"
records, rows = map(list, zip(*eligible))
y = np.asarray([r[target_key] for r in records])
labels = sorted(set(y))
groups = np.asarray([r["split_group_id"] for r in records])
named = matrix(rows, list(FAMILIES), "normalized")
vectorizer = DictVectorizer(sparse=False)
raw = vectorizer.fit_transform([json.loads(r["raw"]) for r in rows])
scores = []
predictions = []
for seed in (42, 123, 2026, 3407, 7777):
    train, test = split(groups, seed)
    audit(records, train, test)
    for method, values in (("normalized_selected45", named), ("raw_ast_selected45", raw)):
        selected = choose(values[train], .90, 45)
        xtrain, xtest = dense(values[train][:, selected], values[test][:, selected])
        guesses = LogisticRegression(max_iter=600).fit(xtrain, y[train]).predict(xtest)
        score = f1_score(y[test], guesses, labels=labels, average="macro", zero_division=0)
        scores.append(dict(seed=seed, method=method, selected_coordinates=len(selected),
                           train_rows=len(train), test_rows=len(test), macro_f1=score))
        predictions.extend(dict(seed=seed, method=method, sample_id=records[i]["sample_id"],
                                target=y[i], prediction=guess) for i, guess in zip(test, guesses))
        print(seed, method, len(selected), score, flush=True)
for filename, data in (("per_seed.csv", scores), ("predictions.csv", predictions)):
    with (OUT / filename).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
