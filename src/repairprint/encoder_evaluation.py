"""Use exactly the frozen CPU cohort split and lexical comparison population."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import pyarrow.parquet as pq
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, log_loss
from sklearn.preprocessing import StandardScaler

from .data import ROOT, atomic_json, parquet
from .experiments import audit, save

def run(cohort, encoder):
    dataset = "debugbench" if cohort == "public" else "codenet"
    source = ROOT / f"data/processed/{cohort}/records.parquet"
    fields = ["sample_id", "language", "split_group_id", "problem_id", "source_hash",
              "normalized_source_hash", "pair_hash", "benchmark_category", "execution_status"]
    rows = pq.read_table(source, columns=fields, filters=[("dataset_id", "=", dataset)]).to_pylist()
    row_index = {row["sample_id"]: i for i, row in enumerate(rows)}
    splits = pq.read_table(ROOT / f"data/splits/{dataset}.parquet").to_pylist()
    groups = {}
    for row in splits:
        group = groups.setdefault((row["protocol"], row["seed"]), {})
        group.setdefault(row["role"], []).append(row_index[row["sample_id"]])
    label = "benchmark_category" if cohort == "public" else "execution_status"
    labels = np.asarray([row[label] or "" for row in rows])
    classes = sorted({labels[i] for group in groups.values() for values in group.values() for i in values})
    predictions, metrics = [], []
    for context in (256, 512):
        receipt = json.loads((ROOT / f"artifacts/jobs/{cohort}_{encoder}_{context}.json").read_text())
        directory = ROOT / receipt["path"]
        arrays = []
        identifiers = []
        for path in sorted(directory.glob("*.npz")):
            if not path.stem.isdigit():
                continue
            with np.load(path, allow_pickle=False) as block:
                identifiers.extend(block["keys"].tolist())
                arrays.append(block["vectors"])
        matrix = np.concatenate(arrays)
        if len(identifiers) != receipt["samples"] or len(identifiers) != len(rows) or len(set(identifiers)) != len(rows):
            raise ValueError("embedding shard coverage differs from cohort")
        ordered = {key: i for i, key in enumerate(identifiers)}
        matrix = matrix[[ordered[row["sample_id"]] for row in rows]]
        if not np.isfinite(matrix).all():
            raise ValueError("invalid encoder features")
        for (protocol, seed), indices in groups.items():
            train, test = indices["train"], indices["test"]
            audit(rows, train, test)
            start = time.perf_counter()
            scaler = StandardScaler()
            train_x = scaler.fit_transform(matrix[train])
            test_x = scaler.transform(matrix[test])
            model = LogisticRegression(max_iter=600).fit(train_x, labels[train])
            guess = model.predict(test_x)
            probability = np.zeros((len(test), len(classes)))
            probability[:, [classes.index(value) for value in model.classes_]] = model.predict_proba(test_x)
            metrics.append(dict(dataset=dataset, method=encoder, context=context, protocol=protocol,
                                seed=seed, n_train=len(train), n_test=len(test),
                                macro_f1=f1_score(labels[test], guess, labels=classes, average="macro", zero_division=0),
                                log_loss=log_loss(labels[test], probability, labels=classes),
                                fit_predict_seconds=time.perf_counter() - start))
            predictions.extend(dict(sample_id=rows[i]["sample_id"], seed=seed, protocol=protocol, context=context,
                                    label=labels[i], prediction=value, probabilities=p.tolist())
                               for i, value, p in zip(test, guess, probability))
            print(metrics[-1], flush=True)
    output = ROOT / f"results/encoders/{cohort}_{encoder}"
    output.mkdir(parents=True, exist_ok=True)
    save(output / "metrics.csv", metrics)
    parquet(output / "predictions.parquet", predictions)
    atomic_json(output / "receipt.json", dict(analyses=len(metrics), classes=classes))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cohort", choices=("public", "codenet"))
    parser.add_argument("encoder")
    args = parser.parse_args()
    run(args.cohort, args.encoder)
