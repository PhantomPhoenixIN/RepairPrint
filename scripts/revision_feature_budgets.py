"""Training-only feature-budget sensitivity on original DebugBench splits."""

import csv
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from repairprint.experiments import audit, choose, dense, load, matrix, split
from repairprint.representation import FAMILIES


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/revision_v2/feature_budgets"
OUT.mkdir(parents=True, exist_ok=True)
records, rows = load("public")
eligible = [(r, x) for r, x in zip(records, rows) if r["dataset_id"] == "debugbench"
            and r["benchmark_category"] and r["repair_available"] and r["specification"]]
records, rows = map(list, zip(*eligible))
names = list(FAMILIES)
static = matrix(rows, names, "normalized")
target = np.array([r["benchmark_category"] for r in records])
groups = np.array([r["split_group_id"] for r in records])
results = []
for seed in (42, 123, 2026, 3407, 7777):
    train, test = split(groups, seed)
    audit(records, train, test)
    for budget in (10, 20, 30, 45, 60, 70):
        selected = choose(static[train], .90, budget)
        xtrain, xtest = dense(static[train][:, selected], static[test][:, selected])
        model = LogisticRegression(max_iter=600).fit(xtrain, target[train])
        guess = model.predict(xtest)
        results.append(dict(seed=seed, requested_budget=budget, actual_coordinates=len(selected),
                            n_train=len(train), n_test=len(test),
                            macro_f1=f1_score(target[test], guess, average="macro", zero_division=0),
                            selected_coordinates=";".join(names[i] for i in selected)))
with (OUT / "per_seed.csv").open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(results[0]))
    writer.writeheader()
    writer.writerows(results)
print({budget: round(np.mean([r["macro_f1"] for r in results if r["requested_budget"] == budget]), 4)
       for budget in (10, 20, 30, 45, 60, 70)})
