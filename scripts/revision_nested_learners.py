"""Group-disjoint development selection of source-vector learners."""
import csv
import os
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupShuffleSplit

from repairprint.experiments import audit, choose, dense, load, matrix, split
from repairprint.representation import FAMILIES

ROOT = Path(__file__).resolve().parents[1]
cohort = os.environ.get("RP_COHORT", "debugbench")
if cohort not in ("debugbench", "codenet"):
    raise ValueError(cohort)
records, rows = load("public" if cohort == "debugbench" else "codenet")
corrected_cohort = "public" if cohort == "debugbench" else "codenet"
corrected = pq.read_table(ROOT / "data/processed_v2" / corrected_cohort / "features.parquet",
                          columns=["sample_id", "normalized"]).to_pylist()
if [r["sample_id"] for r in records] != [r["sample_id"] for r in corrected]:
    raise AssertionError("corrected feature identities differ from records")
rows = corrected
if cohort == "debugbench":
    eligible = [(r, x) for r, x in zip(records, rows)
                if r["dataset_id"] == "debugbench" and r["benchmark_category"]
                and r["repair_available"] and r["specification"]]
else:
    eligible = [(r, x) for r, x in zip(records, rows)
                if r["dataset_id"] == "codenet" and r["execution_status"]]
records, rows = map(list, zip(*eligible))
target_key = "benchmark_category" if cohort == "debugbench" else "execution_status"
y = np.array([r[target_key] for r in records])
labels = np.unique(y)
groups = np.array([r["split_group_id"] for r in records])
features = matrix(rows, list(FAMILIES), "normalized")

def candidates(seed):
    return {
        "logistic_C0.1": LogisticRegression(C=.1, max_iter=600),
        "logistic_C1": LogisticRegression(C=1, max_iter=600),
        "forest_leaf3": RandomForestClassifier(n_estimators=150, min_samples_leaf=3,
                                                 n_jobs=4, random_state=seed),
        "forest_leaf10": RandomForestClassifier(n_estimators=150, min_samples_leaf=10,
                                                  n_jobs=4, random_state=seed),
    }

out = ROOT / "results/revision_v2/nested_learners_corrected" / cohort
out.mkdir(parents=True, exist_ok=True)
selection_rows = []
test_rows = []
for seed in (42, 123, 2026, 3407, 7777):
    train, test = split(groups, seed)
    audit(records, train, test)
    fit_rel, dev_rel = next(GroupShuffleSplit(n_splits=1, test_size=.25,
                                               random_state=seed).split(train, y[train], groups[train]))
    fit, dev = train[fit_rel], train[dev_rel]
    assert not (set(groups[fit]) & set(groups[dev]))
    assert not (set(groups[train]) & set(groups[test]))
    selected = choose(features[fit], .90, 45)
    xfit, xdev = dense(features[fit][:, selected], features[dev][:, selected])
    scores = {}
    for name, model in candidates(seed).items():
        model.fit(xfit, y[fit])
        score = f1_score(y[dev], model.predict(xdev), labels=labels,
                         average="macro", zero_division=0)
        scores[name] = score
        selection_rows.append(dict(seed=seed, candidate=name, fit_rows=len(fit), dev_rows=len(dev),
                                   selected_coordinates=len(selected), dev_macro_f1=score))
    winner = max(sorted(scores), key=lambda name: scores[name])
    final_selected = choose(features[train], .90, 45)
    xtrain, xtest = dense(features[train][:, final_selected], features[test][:, final_selected])
    model = candidates(seed)[winner]
    model.fit(xtrain, y[train])
    test_rows.append(dict(seed=seed, winner=winner, dev_macro_f1=scores[winner],
                          train_rows=len(train), test_rows=len(test),
                          selected_coordinates=len(final_selected),
                          test_macro_f1=f1_score(y[test], model.predict(xtest), labels=labels,
                                                 average="macro", zero_division=0)))
    print(cohort, seed, winner, test_rows[-1]["test_macro_f1"], flush=True)
for name, data in (("development.csv", selection_rows), ("test.csv", test_rows)):
    with (out / name).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
