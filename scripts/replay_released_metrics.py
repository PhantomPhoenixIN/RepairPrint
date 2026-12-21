"""Replay released v4 primary scores without loading datasets or model weights."""
from collections import Counter
import csv
import logging
from pathlib import Path

import pyarrow.parquet as pq
from master_research_audit import replay_f1, save_json

ROOT = Path(__file__).resolve().parents[1]


def main():
    logs = ROOT / "logs/master_20261221"
    logs.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s RepairPrint_release_replay %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(logs / "released_metric_replay.log")])
    base = ROOT / "reproducibility/audit_20261221/05_classification/codenet_v4"
    checks = []
    for row in csv.DictReader((base / "per_seed.csv").open()):
        seed, method = int(row["seed"]), row["method"]
        path = base / f"predictions_{seed}_{method}.parquet"
        counts, old_counts = Counter(), Counter()
        changed = 0
        for record in pq.read_table(path).to_pylist():
            if record["seed"] != seed or record["method"] != method:
                raise AssertionError("Prediction partition metadata mismatch")
            counts[record["label"], record["prediction"]] += 1
            old_counts[record["label"], record["previous_v3_prediction"]] += 1
            changed += record["prediction"] != record["previous_v3_prediction"]
        labels = sorted({truth for truth, _ in counts})
        current, previous = replay_f1(counts, labels), replay_f1(old_counts, labels)
        if abs(current-float(row["macro_f1"]))>1e-12 or abs(previous-float(row["previous_v3_macro_f1"]))>1e-12:
            raise AssertionError("Released primary metric mismatch")
        if sum(counts.values()) != int(row["n_test"]) or changed != int(row["changed_predictions"]):
            raise AssertionError("Released population/change count mismatch")
        checks.append(dict(seed=seed, method=method, rows=sum(counts.values()), macro_f1=current, previous_v3_macro_f1=previous, changed_predictions=changed))
    output = ROOT / "results/master_20261221/18_reproducibility/released_metric_replay.json"
    save_json(output, dict(status="Completed", checked_fits=len(checks), checks=checks,
                           scope="Arithmetic replay from released task predictions; not model retraining or scientific label validation"))
    logging.info("RUN_STATUS=SUCCESS fits=%d", len(checks))


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        logging.getLogger(__name__).exception("RUN_STATUS=FAILED")
        raise
