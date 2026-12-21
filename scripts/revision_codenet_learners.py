"""Exploratory fixed-learner CodeNet comparison on frozen grouped splits."""

import csv
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, matthews_corrcoef
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import LinearSVC

from repairprint.experiments import audit, choose, dense, matrix, split
from repairprint.representation import FAMILIES
from repairprint.representation_v2 import VERSION


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/revision_v2/nonlinear_learners/codenet_corrected_per_seed.csv"
records = pq.read_table(ROOT / "data/processed/codenet/records.parquet",
                        columns=["sample_id", "dataset_id", "execution_status", "split_group_id",
                                 "problem_id", "source_hash", "normalized_source_hash", "pair_hash"]).to_pylist()
rows = pq.read_table(ROOT / "data/processed_v2/codenet/features.parquet",
                     columns=["sample_id", "normalized"]).to_pylist()
if [r["sample_id"] for r in records] != [r["sample_id"] for r in rows]:
    raise AssertionError("corrected feature identities differ")
eligible = [(record, row) for record, row in zip(records, rows)
            if record["dataset_id"] == "codenet" and record["execution_status"]]
records, rows = map(list, zip(*eligible))
target = np.array([record["execution_status"] for record in records])
groups = np.array([record["split_group_id"] for record in records])
static = matrix(rows, list(FAMILIES), "normalized")
with (ROOT / "results/revision_v2/classification_corrected/codenet/per_seed.csv").open(newline="") as handle:
    baseline = {int(row["seed"]): float(row["macro_f1"]) for row in csv.DictReader(handle)
                if row["method"] == "normalized_selected45"}
results = list(csv.DictReader(OUT.open())) if OUT.exists() else []
completed = {(int(row["seed"]), row["learner"]) for row in results}

for seed in (42, 123, 2026, 3407, 7777):
    train, test = split(groups, seed)
    audit(records, train, test)
    selected = choose(static[train], .90, 45)
    xtrain, xtest = dense(static[train][:, selected], static[test][:, selected])
    learners = {
        "logistic": LogisticRegression(max_iter=600),
        "linear_svm": LinearSVC(C=1.0, dual=False, max_iter=3000),
        "random_forest": RandomForestClassifier(n_estimators=200, min_samples_leaf=3,
                                                   random_state=seed, n_jobs=4),
        "hist_gradient_boosting": HistGradientBoostingClassifier(max_iter=120, max_leaf_nodes=15,
                                                                    l2_regularization=1.0, random_state=seed),
        "compact_mlp": MLPClassifier(hidden_layer_sizes=(64,), alpha=.01, max_iter=250,
                                      early_stopping=False, random_state=seed),
    }
    for name, learner in learners.items():
        if (seed, name) in completed:
            continue
        if name == "compact_mlp":
            encoder = LabelEncoder().fit(target[train])
            learner.fit(xtrain, encoder.transform(target[train]))
            prediction = encoder.inverse_transform(learner.predict(xtest))
        else:
            learner.fit(xtrain, target[train])
            prediction = learner.predict(xtest)
        results.append(dict(extractor=VERSION, seed=seed, learner=name, n_train=len(train), n_test=len(test),
                            selected_coordinates=len(selected),
                            accuracy=accuracy_score(target[test], prediction),
                            balanced_accuracy=balanced_accuracy_score(target[test], prediction),
                            macro_f1=f1_score(target[test], prediction, average="macro", zero_division=0),
                            weighted_f1=f1_score(target[test], prediction, average="weighted", zero_division=0),
                            mcc=matthews_corrcoef(target[test], prediction)))
        if name == "logistic" and abs(results[-1]["macro_f1"] - baseline[seed]) > 1e-10:
            raise AssertionError(f"corrected logistic baseline mismatch for {seed}")
        print(seed, name, results[-1]["macro_f1"], flush=True)
        temporary = OUT.with_suffix(".tmp")
        with temporary.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(results[0]))
            writer.writeheader()
            writer.writerows(results)
        temporary.replace(OUT)
