"""Fixed-budget downstream-learner check on original DebugBench grouped splits."""

import csv
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, matthews_corrcoef
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import LinearSVC

from repairprint.experiments import audit, choose, dense, load, matrix, split
from repairprint.representation import FAMILIES

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/revision_v2/nonlinear_learners"
OUT.mkdir(parents=True, exist_ok=True)
records, rows = load("public")
eligible = [(r, x) for r, x in zip(records, rows) if r["dataset_id"] == "debugbench"
            and r["benchmark_category"] and r["repair_available"] and r["specification"]]
records, rows = map(list, zip(*eligible))
target = np.array([r["benchmark_category"] for r in records])
groups = np.array([r["split_group_id"] for r in records])
static = matrix(rows, list(FAMILIES), "normalized")
results = []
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
        if name == "compact_mlp":
            encoder = LabelEncoder().fit(target[train])
            learner.fit(xtrain, encoder.transform(target[train]))
            prediction = encoder.inverse_transform(learner.predict(xtest))
        else:
            learner.fit(xtrain, target[train])
            prediction = learner.predict(xtest)
        results.append(dict(seed=seed, learner=name, n_train=len(train), n_test=len(test),
                            selected_coordinates=len(selected),
                            accuracy=accuracy_score(target[test], prediction),
                            balanced_accuracy=balanced_accuracy_score(target[test], prediction),
                            macro_f1=f1_score(target[test], prediction, average="macro", zero_division=0),
                            weighted_f1=f1_score(target[test], prediction, average="weighted", zero_division=0),
                            mcc=matthews_corrcoef(target[test], prediction)))
        print(seed, name, results[-1]["macro_f1"], flush=True)
with (OUT / "per_seed.csv").open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(results[0]))
    writer.writeheader()
    writer.writerows(results)
