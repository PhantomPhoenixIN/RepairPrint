"""Rerun grouped source-only probes with versioned corrected feature matrices."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from repairprint.experiments import audit, choose, dense, matrix, split
from repairprint.representation import FAMILIES
from repairprint.representation_v3 import VERSION


ROOT = Path(__file__).resolve().parents[1]
SEEDS = (42, 123, 2026, 3407, 7777)


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(cohort):
    field = "benchmark_category" if cohort == "public" else "execution_status"
    dataset = "debugbench" if cohort == "public" else "codenet"
    records = pq.read_table(ROOT / "data/processed" / cohort / "records.parquet",
                            columns=["sample_id", "dataset_id", "problem_id", "split_group_id",
                                     "source_hash", "normalized_source_hash", "pair_hash", field]).to_pylist()
    old = pq.read_table(ROOT / "data/processed_v2" / cohort / "features.parquet",
                        columns=["sample_id", "normalized"]).to_pylist()
    corrected_path = ROOT / "data/processed_v3" / cohort / "features.parquet"
    corrected = pq.read_table(corrected_path, columns=["sample_id", "normalized"]).to_pylist()
    if [r["sample_id"] for r in records] != [r["sample_id"] for r in old] or [r["sample_id"] for r in records] != [r["sample_id"] for r in corrected]:
        raise AssertionError("v3 feature identities differ from frozen records")
    eligible = [i for i, record in enumerate(records) if record["dataset_id"] == dataset and record[field]]
    if cohort == "public":
        # Match the frozen DebugBench eligibility exactly.
        extra = pq.read_table(ROOT / "data/processed/public/records.parquet",
                              columns=["repair_available", "specification"]).to_pylist()
        eligible = [i for i in eligible if extra[i]["repair_available"] and extra[i]["specification"]]
    records = [records[i] for i in eligible]
    old = [old[i] for i in eligible]
    corrected = [corrected[i] for i in eligible]
    labels = sorted({record[field] for record in records})
    target = np.array([record[field] for record in records])
    groups = np.array([record["split_group_id"] for record in records])
    names = list(FAMILIES)
    old_x = matrix(old, names, "normalized")
    new_x = matrix(corrected, names, "normalized")
    with (ROOT / "results/revision_v2/classification_corrected" / dataset / "per_seed.csv").open(newline="") as handle:
        frozen = {(int(row["seed"]), row["method"]): float(row["macro_f1"])
                  for row in csv.DictReader(handle)}
    changed_rows = int(np.any(~np.isclose(old_x, new_x, equal_nan=True), axis=1).sum())
    metrics, selections, predictions = [], [], []
    for seed in SEEDS:
        train, test = split(groups, seed)
        audit(records, train, test)
        old_chosen = choose(old_x[train], .90, 45)
        old_train, old_test = dense(old_x[train][:, old_chosen], old_x[test][:, old_chosen])
        old_prediction = LogisticRegression(max_iter=600).fit(old_train, target[train]).predict(old_test)
        old_score = f1_score(target[test], old_prediction, labels=labels, average="macro", zero_division=0)
        if abs(old_score - frozen[seed, "normalized_selected45"]) > 1e-10:
            raise AssertionError(f"frozen {dataset}/{seed} score did not replay")
        chosen = choose(new_x[train], .90, 45)
        for method, columns in (("normalized_selected45", chosen), ("normalized_full70", list(range(len(names))))):
            train_x, test_x = dense(new_x[train][:, columns], new_x[test][:, columns])
            model = LogisticRegression(max_iter=600).fit(train_x, target[train])
            prediction = model.predict(test_x)
            score = f1_score(target[test], prediction, labels=labels, average="macro", zero_division=0)
            metrics.append(dict(dataset=dataset, extractor=VERSION, seed=seed, method=method,
                                n_train=len(train), n_test=len(test), dimensions=len(columns), macro_f1=score))
            selections.extend(dict(seed=seed, method=method, coordinate=names[i]) for i in columns)
            predictions.extend(dict(dataset=dataset, extractor=VERSION, seed=seed, method=method,
                                    sample_id=records[i]["sample_id"], group=groups[i],
                                    label=target[i], prediction=guess)
                               for i, guess in zip(test, prediction))
            print(dataset, seed, method, score, flush=True)
    output = ROOT / "results/revision_v3/classification_corrected" / dataset
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "per_seed.csv", metrics)
    write_csv(output / "selected_coordinates.csv", selections)
    pq.write_table(pa.Table.from_pylist(predictions), output / "predictions.parquet", compression="zstd")
    receipt = dict(extractor=VERSION, dataset=dataset, eligible_rows=len(records), changed_feature_rows=changed_rows,
                   feature_file=str(corrected_path.relative_to(ROOT)),
                   feature_sha256=hashlib.sha256(corrected_path.read_bytes()).hexdigest(),
                   seeds=list(SEEDS), models=len(metrics), prediction_rows=len(predictions))
    (output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("cohort", choices=("public", "codenet"))
    run(cli.parse_args().cohort)
