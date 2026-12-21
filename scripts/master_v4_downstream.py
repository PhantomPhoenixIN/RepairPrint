"""Five-seed corrected CodeNet probes and exact bucket diagnostics.

This is a narrow version-propagation study on the previously inspected native
status population. It is exploratory and does not replace the full baseline,
transfer, or independent-validation agenda.
"""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import csv
import fcntl
import json
import logging
import math
import os
from pathlib import Path
import resource
import sys
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report,
                             confusion_matrix, f1_score, matthews_corrcoef, precision_score, recall_score)
from repairprint.experiments import audit, choose, dense, matrix, split
from repairprint.representation import FAMILIES
from repairprint.representation_v4 import VERSION
from master_research_audit import digest, save_csv, save_json

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/master_20261221/05_classification/codenet_v4"
LOG = logging.getLogger("RepairPrint_v4_downstream")
SEEDS = (42, 123, 2026, 3407, 7777)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lock = (OUT / "run.lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    logdir = ROOT / "logs/master_20261221"
    logdir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s pid=%(process)d %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(logdir / "v4_downstream.log")])
    start = time.monotonic()
    started = datetime.now(timezone.utc).isoformat()
    feature_file = ROOT / "data/processed_v4/codenet/features.parquet"
    feature_receipt = json.loads((feature_file.parent / "receipt.json").read_text())
    if feature_receipt["status"] != "Completed" or feature_receipt["features_sha256"] != digest(feature_file):
        raise RuntimeError("Upstream cache is not validated")
    config = dict(extractor=VERSION, features_sha256=feature_receipt["features_sha256"], seeds=list(SEEDS),
                  selector="training-only constant/correlation .90/coverage-order cap45", learner="LogisticRegression(max_iter=600), fixed regularization",
                  source_sha256=digest(__file__), analysis="exploratory version propagation; no test tuning")
    config_file = OUT / "configuration.json"
    if config_file.exists() and json.loads(config_file.read_text()) != config:
        raise RuntimeError("Checkpoint configuration changed")
    save_json(config_file, config)
    fields = ["sample_id", "dataset_id", "execution_status", "split_group_id", "problem_id", "source_hash", "normalized_source_hash", "pair_hash", "language"]
    records = pq.read_table(ROOT / "data/processed/codenet/records.parquet", columns=fields).to_pylist()
    features = pq.read_table(feature_file, columns=["sample_id", "normalized"]).to_pylist()
    if [r["sample_id"] for r in records] != [r["sample_id"] for r in features]:
        raise RuntimeError("Unaligned record and feature identities")
    indices = [i for i, r in enumerate(records) if r["dataset_id"] == "codenet" and r["execution_status"]]
    records, features = [records[i] for i in indices], [features[i] for i in indices]
    y = np.array([r["execution_status"] for r in records])
    groups = np.array([r["split_group_id"] for r in records])
    labels = sorted(set(y))
    names = list(FAMILIES)
    x = matrix(features, names, "normalized")
    reference = defaultdict(dict)
    for batch in pq.ParquetFile(ROOT / "results/revision_v3/classification_corrected/codenet/predictions.parquet").iter_batches(batch_size=65536):
        for row in batch.to_pylist():
            reference[int(row["seed"]), row["method"]][row["sample_id"]] = (row["label"], row["prediction"])
    rows, selected_rows, reports, first_selected = [], [], [], None
    for seed in SEEDS:
        train, test = split(groups, seed)
        audit(records, train, test)
        chosen = choose(x[train], .90, 45)
        if first_selected is None:
            first_selected = chosen
        for method, columns in (("normalized_selected45", chosen), ("normalized_full70", list(range(len(names))))):
            checkpoint = OUT / f"seed_{seed}_{method}.json"
            prediction_path = OUT / f"predictions_{seed}_{method}.parquet"
            if checkpoint.exists():
                saved = json.loads(checkpoint.read_text())
                if saved["configuration"] != config or saved["prediction_sha256"] != digest(prediction_path):
                    raise RuntimeError("Invalid fitted split checkpoint")
                rows.append(saved["metrics"])
                selected_rows.extend(saved["selection"])
                reports.append(saved["class_report"])
                LOG.info("Validated completed fit seed=%d method=%s; skipping", seed, method)
                continue
            began = time.monotonic()
            fit_x, test_x = dense(x[train][:, columns], x[test][:, columns])
            model = LogisticRegression(max_iter=600).fit(fit_x, y[train])
            prediction = model.predict(test_x)
            ref = reference[seed, method]
            if set(ref) != {records[i]["sample_id"] for i in test}:
                raise RuntimeError("v3/v4 held-out population differs")
            previous = np.array([ref[records[i]["sample_id"]][1] for i in test])
            if any(ref[records[i]["sample_id"]][0] != y[i] for i in test):
                raise RuntimeError("v3/v4 labels differ")
            metric = dict(dataset="codenet", extractor=VERSION, seed=seed, method=method, n_train=len(train), n_test=len(test),
                dimensions=len(columns), macro_f1=f1_score(y[test], prediction, labels=labels, average="macro", zero_division=0),
                weighted_f1=f1_score(y[test], prediction, average="weighted", zero_division=0),
                accuracy=accuracy_score(y[test], prediction), balanced_accuracy=balanced_accuracy_score(y[test], prediction),
                macro_precision=precision_score(y[test], prediction, labels=labels, average="macro", zero_division=0),
                macro_recall=recall_score(y[test], prediction, labels=labels, average="macro", zero_division=0),
                mcc=matthews_corrcoef(y[test], prediction), previous_v3_macro_f1=f1_score(y[test], previous, labels=labels, average="macro", zero_division=0),
                changed_predictions=int(np.sum(prediction != previous)), fit_predict_seconds=time.monotonic()-began)
            predictions = [dict(sample_id=records[i]["sample_id"], group=groups[i], label=y[i], prediction=guess,
                                previous_v3_prediction=old, seed=seed, method=method, extractor=VERSION)
                           for i, guess, old in zip(test, prediction, previous)]
            temporary = prediction_path.with_suffix(".part")
            pq.write_table(pa.Table.from_pylist(predictions), temporary, compression="zstd")
            os.replace(temporary, prediction_path)
            selection = [dict(seed=seed, method=method, coordinate=names[c]) for c in columns]
            report = dict(seed=seed, method=method, labels=labels,
                          classes=classification_report(y[test], prediction, labels=labels, output_dict=True, zero_division=0),
                          confusion_matrix=confusion_matrix(y[test], prediction, labels=labels).tolist())
            save_json(checkpoint, dict(configuration=config, metrics=metric, selection=selection,
                      prediction_sha256=digest(prediction_path), class_report=report))
            rows.append(metric); selected_rows.extend(selection); reports.append(report)
            LOG.info("seed=%d method=%s macro_f1=%.9f previous=%.9f changed=%d", seed, method, metric["macro_f1"], metric["previous_v3_macro_f1"], metric["changed_predictions"])
    save_csv(OUT / "per_seed.csv", rows)
    save_csv(OUT / "selected_coordinates.csv", selected_rows)
    save_json(OUT / "class_reports.json", reports)
    collisions = []
    for name, columns in (("full70", list(range(len(names)))), ("selected45", first_selected)):
        buckets = defaultdict(Counter)
        for row, label in zip(features, y):
            buckets[tuple(row["normalized"][names[c]] for c in columns)][str(label)] += 1
        n = len(features)
        mixed = [bucket for bucket in buckets.values() if len(bucket) > 1]
        accuracy = sum(max(bucket.values()) for bucket in buckets.values()) / n
        entropy = sum(-sum(count*math.log2(count/sum(bucket.values())) for count in bucket.values()) for bucket in buckets.values()) / n
        collisions.append(dict(dataset="codenet", extractor=VERSION, representation=name, rows=n, coordinates=len(columns),
            buckets=len(buckets), mixed_label_buckets=len(mixed), mixed_label_program_fraction=sum(sum(b.values()) for b in mixed)/n,
            empirical_oracle_accuracy=accuracy, empirical_min_error=1-accuracy, conditional_label_entropy_bits=entropy))
    save_csv(OUT / "collision_summary.csv", collisions)
    usage = resource.getrusage(resource.RUSAGE_SELF)
    save_json(OUT / "receipt.json", dict(status="Completed", configuration=config, fits=len(rows), eligible_rows=len(records),
        started_utc=started, completed_utc=datetime.now(timezone.utc).isoformat(), wall_seconds=time.monotonic()-start,
        cpu_seconds=usage.ru_utime+usage.ru_stime, peak_host_rss_kib=usage.ru_maxrss, gpu_hours=0, generated_tokens=0,
        pbs_job_id=os.getenv("PBS_JOBID"), limitations="Narrow fixed-learner propagation only; broader version-dependent secondary controls and transfer remain open"))
    LOG.info("RUN_STATUS=SUCCESS")


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        LOG.exception("RUN_STATUS=FAILED")
        raise
