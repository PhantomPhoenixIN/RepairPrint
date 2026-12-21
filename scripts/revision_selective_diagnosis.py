"""Group-disjoint validation threshold for selective DebugBench diagnosis."""

import csv
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupShuffleSplit

from repairprint.experiments import audit, choose, dense, matrix, split
from repairprint.representation import FAMILIES
from repairprint.representation_v2 import VERSION


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/revision_v2/selective_diagnosis_corrected"
OUT.mkdir(parents=True, exist_ok=True)
records = pq.read_table(ROOT / "data/processed/public/records.parquet",
                        columns=["sample_id", "dataset_id", "benchmark_category", "split_group_id",
                                 "problem_id", "source_hash", "normalized_source_hash", "pair_hash",
                                 "repair_available", "specification"]).to_pylist()
rows = pq.read_table(ROOT / "data/processed_v2/public/features.parquet",
                     columns=["sample_id", "normalized"]).to_pylist()
if [r["sample_id"] for r in records] != [r["sample_id"] for r in rows]:
    raise AssertionError("corrected feature identities differ")
eligible = [(record, row) for record, row in zip(records, rows)
            if record["dataset_id"] == "debugbench" and record["benchmark_category"]
            and record["repair_available"] and record["specification"]]
records, rows = map(list, zip(*eligible))
target = np.array([record["benchmark_category"] for record in records])
groups = np.array([record["split_group_id"] for record in records])
features = matrix(rows, list(FAMILIES), "normalized")
summary, predictions = [], []

for seed in (42, 123, 2026, 3407, 7777):
    outer_train, test = split(groups, seed)
    audit(records, outer_train, test)
    local_fit, local_dev = next(GroupShuffleSplit(n_splits=1, test_size=.25,
                                                  random_state=seed + 10000).split(
                                                      outer_train, groups=groups[outer_train]))
    fit, dev = outer_train[local_fit], outer_train[local_dev]
    audit(records, fit, dev)
    selected = choose(features[fit], .90, 45)
    fit_x, dev_x = dense(features[fit][:, selected], features[dev][:, selected])
    _, test_x = dense(features[fit][:, selected], features[test][:, selected])
    model = LogisticRegression(max_iter=600).fit(fit_x, target[fit])
    dev_confidence = model.predict_proba(dev_x).max(axis=1)
    threshold = float(np.sort(dev_confidence)[len(dev_confidence) // 2])
    probabilities = model.predict_proba(test_x)
    confidence = probabilities.max(axis=1)
    prediction = model.classes_[probabilities.argmax(axis=1)]
    accepted = confidence >= threshold
    if not accepted.any():
        raise AssertionError("validation threshold rejected the entire test set")
    correct = prediction == target[test]
    summary.append(dict(extractor=VERSION, seed=seed, fit_rows=len(fit), dev_rows=len(dev), test_rows=len(test),
                        fit_groups=len(set(groups[fit])), dev_groups=len(set(groups[dev])),
                        test_groups=len(set(groups[test])), selected_coordinates=len(selected),
                        validation_threshold=threshold,
                        validation_coverage=float(np.mean(dev_confidence >= threshold)),
                        test_coverage=float(np.mean(accepted)), full_test_error=float(1 - correct.mean()),
                        accepted_test_error=float(1 - correct[accepted].mean()),
                        full_test_macro_f1=float(f1_score(target[test], prediction, average="macro", zero_division=0)),
                        accepted_test_macro_f1=float(f1_score(target[test][accepted], prediction[accepted],
                                                               labels=model.classes_, average="macro", zero_division=0))))
    for index, guess, conf, keep in zip(test, prediction, confidence, accepted):
        predictions.append(dict(extractor=VERSION, seed=seed, sample_id=records[index]["sample_id"],
                                group=groups[index], truth=target[index], prediction=guess,
                                confidence=float(conf), accepted=int(keep)))
    print(seed, summary[-1]["test_coverage"], summary[-1]["accepted_test_error"], flush=True)

for filename, data in (("per_seed.csv", summary), ("predictions.csv", predictions)):
    with (OUT / filename).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
(OUT / "receipt.json").write_text(json.dumps(dict(seeds=len(summary), prediction_rows=len(predictions),
                                                   threshold_policy="median of group-disjoint validation confidence"),
                                             indent=2) + "\n")
