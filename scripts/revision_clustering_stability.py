"""Grouped-split unsupervised geometry checks on corrected DebugBench vectors."""
import csv
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from repairprint.experiments import audit, choose, dense, load, matrix, split
from repairprint.representation import FAMILIES

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/revision_v2/clustering_stability"
OUT.mkdir(parents=True, exist_ok=True)
records, _ = load("public")
corrected = pq.read_table(ROOT / "data/processed_v2/public/features.parquet",
                          columns=["sample_id", "normalized"]).to_pylist()
if [r["sample_id"] for r in records] != [r["sample_id"] for r in corrected]:
    raise AssertionError("feature identity mismatch")
eligible = [(r, x) for r, x in zip(records, corrected) if r["dataset_id"] == "debugbench"
            and r["benchmark_category"] and r["repair_available"] and r["specification"]]
records, rows = map(list, zip(*eligible))
y = np.asarray([r["benchmark_category"] for r in records])
groups = np.asarray([r["split_group_id"] for r in records])
values = matrix(rows, list(FAMILIES), "normalized")
cluster_count = len(set(y))
results = []
assignments = []
for seed in (42, 123, 2026, 3407, 7777):
    train, test = split(groups, seed)
    audit(records, train, test)
    selected = choose(values[train], .90, 45)
    xtrain, xtest = dense(values[train][:, selected], values[test][:, selected])
    models = {
        "kmeans": KMeans(n_clusters=cluster_count, n_init=10, random_state=seed),
        "gaussian_mixture": GaussianMixture(n_components=cluster_count,
                                             covariance_type="diag", n_init=3, random_state=seed),
    }
    for name, model in models.items():
        model.fit(xtrain)
        clusters = model.predict(xtest)
        result = dict(seed=seed, method=name, train_rows=len(train), test_rows=len(test),
                      clusters=cluster_count, selected_coordinates=len(selected),
                      adjusted_rand=adjusted_rand_score(y[test], clusters),
                      normalized_mi=normalized_mutual_info_score(y[test], clusters))
        results.append(result)
        assignments.extend(dict(seed=seed, method=name,
                                sample_id=records[i]["sample_id"], target=y[i], cluster=int(cluster))
                           for i, cluster in zip(test, clusters))
        print(seed, name, result["adjusted_rand"], result["normalized_mi"], flush=True)
for name, data in (("per_seed.csv", results), ("assignments.csv", assignments)):
    with (OUT / name).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
