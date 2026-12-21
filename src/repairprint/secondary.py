"""Secondary mechanism-category, symptom-transfer, and probe analyses."""
from collections import defaultdict
import json
import math
import time

import numpy as np
from sklearn.cluster import KMeans
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score, f1_score, normalized_mutual_info_score
from sklearn.preprocessing import StandardScaler

import pyarrow.parquet as pq

from .data import ROOT, atomic_json, parquet
from .experiments import audit, choose, dense, load, matrix, save, split
from .representation import FAMILIES

SEEDS = (42, 123, 2026, 3407, 7777)

def fit(x, y, train, test, selected=None):
    if selected is not None:
        x = x[:, selected]
    a, b = dense(x[train], x[test])
    model = LogisticRegression(max_iter=600).fit(a, y[train])
    return model, model.predict(b), model.predict_proba(b)

def evaluate(records, x, y, train, test, protocol, selected=None, seed=42):
    if not len(test) or len(set(y[train])) < 2:
        return None
    audit(records, train, test)
    model, guesses, probability = fit(x, y, train, test, selected)
    labels = sorted(set(y[train]) | set(y[test]))
    row = dict(protocol=protocol, seed=seed, n_train=len(train), n_test=len(test),
               n_features=x.shape[1] if selected is None else len(selected),
               macro_f1=f1_score(y[test], guesses, labels=labels, average="macro", zero_division=0),
               micro_f1=f1_score(y[test], guesses, average="micro"))
    return row, model, guesses, probability

def run_public():
    records, observations = load("public")
    names = list(FAMILIES)
    output = ROOT / "results/secondary_public"
    output.mkdir(parents=True, exist_ok=True)
    all_runs, predictions = [], []
    for dataset in ("humanevalfix", "debugbench"):
        pairs = [(r, x) for r, x in zip(records, observations) if r["dataset_id"] == dataset and r["benchmark_category"]]
        rows, obs = map(list, zip(*pairs))
        x = matrix(obs, names, "normalized")
        y = np.asarray([r["benchmark_category"] for r in rows])
        group = np.asarray([r["split_group_id"] for r in rows])
        for seed in SEEDS:
            train, test = split(group, seed)
            selected = choose(x[train], .90, 45)
            if dataset == "humanevalfix":
                result, model, guess, probabilities = evaluate(rows, x, y, train, test, "within_humanevalfix", selected, seed)
                all_runs.append(result)
                predictions.extend(dict(sample_id=rows[i]["sample_id"], seed=seed, label=y[i], prediction=a,
                                        class_order=model.classes_.tolist(), probability=b.tolist())
                                   for i, a, b in zip(test, guess, probabilities))
                continue
            if seed in SEEDS[:3]:
                sampler = np.random.default_rng(seed)
                train_groups = sampler.permutation(np.unique(group[train]))
                for fraction in (.01, .05, .10, .25, .50, .75, 1.0):
                    cutoff = max(1, math.ceil(len(train_groups) * fraction))
                    indices = train[np.isin(group[train], train_groups[:cutoff])]
                    columns = choose(x[indices], .9, 45)
                    item = evaluate(rows, x, y, indices, test, f"size_{fraction:.2f}", columns, seed) if columns else None
                    if item:
                        all_runs.append(item[0])
                rng = np.random.default_rng(seed + 1)
                ranked = rng.permutation(selected)
                for fraction in (.10, .20, .40, .60, .80):
                    cut = min(len(ranked) - 1, round(len(ranked) * fraction))
                    kept = ranked[cut:]
                    all_runs.append(evaluate(rows, x, y, train, test, f"retrain_missing_{fraction:.2f}", kept, seed)[0])
                    masked = x.copy()
                    masked[np.ix_(test, ranked[:cut])] = np.nan
                    all_runs.append(evaluate(rows, masked, y, train, test, f"inference_missing_{fraction:.2f}", selected, seed)[0])
            if seed != SEEDS[0]:
                continue
            fit_matrix, test_matrix = dense(x[train][:, selected], x[test][:, selected])
            mi = mutual_info_classif(fit_matrix, y[train], random_state=seed)
            corr = np.corrcoef(fit_matrix, rowvar=False)
            save(output / "mutual_information.csv", [dict(feature=names[i], estimator="sklearn_knn", nats=value)
                                                     for i, value in zip(selected, mi)])
            save(output / "feature_correlations.csv", [dict(feature_a=names[i], feature_b=names[j], pearson=corr[a, b])
                                                      for a, i in enumerate(selected) for b, j in enumerate(selected)
                                                      if np.isfinite(corr[a, b])])
            coefficients = fit(x, y, train, test, selected)[0]
            save(output / "feature_importance.csv",
                 [dict(feature=names[i], label=label, coefficient=weight)
                  for label, weights in zip(coefficients.classes_, coefficients.coef_) for i, weight in zip(selected, weights)])
            km = KMeans(n_clusters=len(set(y[train])), n_init=20, random_state=seed).fit(fit_matrix)
            clusters = km.predict(test_matrix)
            save(output / "clustering_results.csv", [dict(method="kmeans", n_test=len(test),
                                                          adjusted_rand=adjusted_rand_score(y[test], clusters),
                                                          normalized_mi=normalized_mutual_info_score(y[test], clusters))])
    save(output / "results.csv", all_runs)
    parquet(output / "humanevalfix_predictions.parquet", predictions)
    historical = pq.read_table(ROOT / "results/debugbench/predictions.parquet").to_pylist()
    diag, risk = [], []
    for method in ("normalized", "token_tfidf", "retrospective_delta_only"):
        pred = [row for row in historical if row["method"] == method and row["seed"] == 42 and row["protocol"] == "grouped"]
        confidence = np.asarray([max(row["probabilities"]) for row in pred])
        hits = np.asarray([row["label"] == row["prediction"] for row in pred])
        for idx in range(10):
            mask = np.minimum(9, np.floor(10 * confidence).astype(int)) == idx
            if mask.any():
                diag.append(dict(method=method, bin=idx, n=int(mask.sum()), mean_confidence=confidence[mask].mean(),
                                 accuracy=hits[mask].mean()))
        thresholds = sorted({float(np.quantile(confidence, q)) for q in np.linspace(0, .95, 20)})
        for threshold in thresholds:
            mask = confidence >= threshold
            risk.append(dict(method=method, coverage=mask.mean(), risk=1 - hits[mask].mean(), threshold=threshold))
    save(output / "calibration_results.csv", diag)
    save(output / "selective_diagnosis_results.csv", risk)
    atomic_json(output / "receipt.json", dict(runs=len(all_runs), humaneval_predictions=len(predictions)))

def run_codenet():
    records, rows = load("codenet")
    output = ROOT / "results/secondary_codenet"
    output.mkdir(parents=True, exist_ok=True)
    names = [key for key in FAMILIES if not key.endswith("_division")]
    x = matrix(rows, names, "normalized")
    y = np.asarray([r["execution_status"] or "" for r in records])
    groups = np.asarray([r["split_group_id"] for r in records])
    generators = np.asarray([r["generator_id"] or "" for r in records])
    origin = np.asarray([r["dataset_id"] for r in records])
    supported = (y != "") & (y != "accepted")
    group_train, group_test = split(groups, 42)
    results = []
    for g in sorted(set(generators) - {""}):
        train = group_train[(generators[group_train] != "") & (generators[group_train] != g) & supported[group_train]]
        test = group_test[(generators[group_test] == g) & supported[group_test]]
        item = evaluate(records, x, y, train, test, f"lomo_b_{g}", choose(x[train], .9, 45)) if len(train) else None
        if item:
            results.append(item[0])
    for source, target in (("codenet", "llmbugfix"), ("llmbugfix", "codenet")):
        train = group_train[(origin[group_train] == source) & supported[group_train]]
        test = group_test[(origin[group_test] == target) & supported[group_test]]
        item = evaluate(records, x, y, train, test, f"{source}_to_{target}", choose(x[train], .9, 45)) if len(train) else None
        if item:
            results.append(item[0])
    save(output / "observed_status_transfer.csv", results)
    strata = defaultdict(lambda: defaultdict(list))
    for i, row in enumerate(records):
        if supported[i]:
            strata[row["problem_id"], row["language"], y[i]][row["dataset_id"]].append(i)
    contrasts = []
    rng = np.random.default_rng(42)
    for name in ("parser_error", "branch", "loop", "index", "call", "adjusted_iteration_extent"):
        index = names.index(name)
        differences = defaultdict(list)
        n = 0
        for (problem, language, status), populations in strata.items():
            if len(populations) != 2:
                continue
            human = x[populations["codenet"], index]
            llm = x[populations["llmbugfix"], index]
            if np.isfinite(human).any() and np.isfinite(llm).any():
                differences[problem].append(float(np.nanmean(llm) - np.nanmean(human)))
                n += 1
        effects = np.asarray([np.mean(values) for values in differences.values()])
        if not len(effects):
            continue
        draws = rng.choice(effects, (2000, len(effects)), replace=True).mean(axis=1)
        lower, upper = np.quantile(draws, [.025, .975])
        contrasts.append(dict(feature=name, overlapping_strata=n, problems=len(effects),
                              llm_minus_human=effects.mean(), lower_95=lower, upper_95=upper))
    save(output / "human_llm_effect_sizes.csv", contrasts)
    atomic_json(output / "receipt.json", dict(transfer_runs=len(results), contrasts=len(contrasts)))

if __name__ == "__main__":
    import argparse
    import os
    parser = argparse.ArgumentParser()
    parser.add_argument("cohort", choices=("public", "codenet"))
    args = parser.parse_args()
    (run_public if args.cohort == "public" else run_codenet)()
