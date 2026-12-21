"""Matched exploratory DebugBench controls on unchanged grouped partitions."""

import csv
import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, matthews_corrcoef

from repairprint.experiments import audit, choose, dense, load, matrix, split
from repairprint.representation import FAMILIES, LANGUAGES, REQUIRES


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/revision_v2/classification_controls"
OUT.mkdir(parents=True, exist_ok=True)
records, rows = load("public")
eligible = [(r, x) for r, x in zip(records, rows) if r["dataset_id"] == "debugbench"
            and r["benchmark_category"] and r["repair_available"] and r["specification"]]
records, rows = map(list, zip(*eligible))
names = list(FAMILIES)
target = np.array([r["benchmark_category"] for r in records])
groups = np.array([r["split_group_id"] for r in records])
static = matrix(rows, names, "normalized")
surface = matrix(rows, ("code_chars", "code_lines", "token_count"), "surface")
validity_names = ("parser_error", "recovery_region", "missing_node")
shared = [i for i, name in enumerate(names) if all(lang in REQUIRES.get(name, LANGUAGES) for lang in LANGUAGES)]
no_validity = [i for i, name in enumerate(names) if FAMILIES[name] != "validity"]
no_operators = [i for i, name in enumerate(names) if FAMILIES[name] != "operator"]
lang_vector = DictVectorizer(sparse=False)
language = lang_vector.fit_transform([{"language=" + r["language"]: 1} for r in records])
raw_dicts = [json.loads(x["raw"]) if isinstance(x["raw"], str) else x["raw"] for x in rows]
results = []


def fit(name, seed, train, test, train_x, test_x):
    model = LogisticRegression(max_iter=600)
    model.fit(train_x, target[train])
    pred = model.predict(test_x)
    return dict(dataset="debugbench", protocol="grouped", seed=seed, method=name,
                n_train=len(train), n_test=len(test), dimensions=train_x.shape[1],
                accuracy=accuracy_score(target[test], pred),
                balanced_accuracy=balanced_accuracy_score(target[test], pred),
                macro_f1=f1_score(target[test], pred, average="macro", zero_division=0),
                weighted_f1=f1_score(target[test], pred, average="weighted", zero_division=0),
                mcc=matthews_corrcoef(target[test], pred))


for seed in (42, 123, 2026, 3407, 7777):
    train, test = split(groups, seed)
    audit(records, train, test)
    selected = choose(static[train], .90, 45)
    variants = {
        "normalized_selected45": static[:, selected],
        "normalized_full70": static,
        "normalized_shared": static[:, shared],
        "normalized_no_validity": static[:, no_validity],
        "normalized_no_operators": static[:, no_operators],
        "missingness_only": np.isnan(static).astype(float),
        "validity_only": static[:, [names.index(x) for x in validity_names]],
        "surface_only": surface,
        "language_only": language,
    }
    raw = DictVectorizer(sparse=False)
    raw_train = raw.fit_transform([raw_dicts[i] for i in train])
    raw_test = raw.transform([raw_dicts[i] for i in test])
    variance = np.var(raw_train, axis=0)
    best = np.argsort(-variance, kind="stable")[:45]
    variants["raw_ast_variance45"] = (raw_train[:, best], raw_test[:, best])
    for name, value in variants.items():
        if isinstance(value, tuple):
            train_x, test_x = dense(*value)
        else:
            train_x, test_x = dense(value[train], value[test])
        result = fit(name, seed, train, test, train_x, test_x)
        results.append(result)
        print(seed, name, result["macro_f1"], flush=True)

with (OUT / "per_seed.csv").open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(results[0]))
    writer.writeheader()
    writer.writerows(results)
