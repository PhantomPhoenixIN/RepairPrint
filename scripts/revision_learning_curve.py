"""Nested grouped DebugBench learning curves with fixed held-out tasks."""

from collections import Counter, defaultdict
import csv
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, balanced_accuracy_score

from repairprint.experiments import audit, choose, dense, load, matrix, split
from repairprint.representation import FAMILIES


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/revision_v2/learning_curve"
OUT.mkdir(parents=True, exist_ok=True)
records, rows = load("public")
eligible = [(r, x) for r, x in zip(records, rows) if r["dataset_id"] == "debugbench"
            and r["benchmark_category"] and r["repair_available"] and r["specification"]]
records, rows = map(list, zip(*eligible))
target = np.array([r["benchmark_category"] for r in records])
groups = np.array([r["split_group_id"] for r in records])
static = matrix(rows, list(FAMILIES), "normalized")
fractions = (.01, .05, .10, .25, .50, .75, 1.0)
results = []


def nested_order(train, seed):
    members = defaultdict(list)
    for index in train:
        members[groups[index]].append(index)
    strata = defaultdict(list)
    for group, indices in members.items():
        native = Counter(target[indices]).most_common(1)[0][0]
        strata[native].append(group)
    rng = np.random.default_rng(seed)
    for values in strata.values():
        rng.shuffle(values)
    order = []
    while any(strata.values()):
        for label in sorted(strata):
            if strata[label]:
                order.append(strata[label].pop())
    return order, members


for holdout_seed in (42, 123, 2026, 3407, 7777):
    train, test = split(groups, holdout_seed)
    audit(records, train, test)
    for subset_seed in (11, 23, 37, 53, 71):
        order, members = nested_order(train, subset_seed)
        for fraction in fractions:
            n_groups = max(1, round(len(order) * fraction))
            chosen_groups = order[:n_groups]
            subset = np.array([index for group in chosen_groups for index in members[group]])
            labels = set(target[subset])
            for method in ("normalized", "token_tfidf"):
                record = dict(holdout_seed=holdout_seed, subset_seed=subset_seed, fraction=fraction,
                              method=method, n_train_records=len(subset), n_train_tasks=n_groups,
                              n_test_records=len(test), train_class_coverage=len(labels),
                              status="complete", macro_f1="", balanced_accuracy="")
                if len(labels) < 2:
                    record["status"] = "insufficient_train_classes"
                else:
                    try:
                        if method == "normalized":
                            selected = choose(static[subset], .90, 45)
                            if not selected:
                                raise ValueError("no varying selected coordinates")
                            xtrain, xtest = dense(static[subset][:, selected], static[test][:, selected])
                        else:
                            lexical = TfidfVectorizer(analyzer=lambda tokens: tokens, min_df=2,
                                                      max_features=30000, sublinear_tf=True)
                            xtrain = lexical.fit_transform([rows[i]["tokens"] for i in subset])
                            xtest = lexical.transform([rows[i]["tokens"] for i in test])
                        model = LogisticRegression(max_iter=600)
                        model.fit(xtrain, target[subset])
                        prediction = model.predict(xtest)
                        record["macro_f1"] = f1_score(target[test], prediction, average="macro", zero_division=0)
                        record["balanced_accuracy"] = balanced_accuracy_score(target[test], prediction)
                    except ValueError as error:
                        record["status"] = "fit_failed:" + str(error)[:80]
                results.append(record)
                print(holdout_seed, subset_seed, fraction, method, record["macro_f1"], record["status"], flush=True)

with (OUT / "per_seed.csv").open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(results[0]))
    writer.writeheader()
    writer.writerows(results)
