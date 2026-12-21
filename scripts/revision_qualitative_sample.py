"""Freeze a traceable, seeded qualitative sample before reading case source."""

from collections import defaultdict
import csv
import json
from pathlib import Path
import random

import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]
RNG = random.Random(20261208)
OUT = ROOT / "results/revision_v2/qualitative"


def stratified(candidates, target):
    groups = defaultdict(list)
    for row in candidates:
        groups[(row["language"], row["native_label"])].append(row)
    for values in groups.values():
        RNG.shuffle(values)
    result = []
    while len(result) < target and any(groups.values()):
        for key in sorted(groups):
            if groups[key] and len(result) < target:
                result.append(groups[key].pop())
    return result


def classification(source):
    p = ROOT / f"results/{source}/predictions.parquet"
    records = defaultdict(dict)
    for batch in pq.ParquetFile(p).iter_batches(columns=["sample_id", "group", "language", "label", "prediction", "method", "seed", "protocol"], batch_size=65536):
        for row in batch.to_pylist():
            if row["seed"] == 42 and row["protocol"] == "grouped" and row["method"] in {"normalized", "token_tfidf"}:
                records[row["sample_id"]][row["method"]] = row
    cells = defaultdict(list)
    for sample, methods in records.items():
        if len(methods) != 2:
            continue
        a, b = methods["normalized"], methods["token_tfidf"]
        nc, lc = a["prediction"] == a["label"], b["prediction"] == a["label"]
        cell = "normalized_only" if nc and not lc else "lexical_only" if lc and not nc else "both_wrong" if not nc and not lc else "both_correct"
        cells[cell].append(dict(case_id=f"qual/{source}/{sample}", source="classification", dataset=source,
                                sample_id=sample, paired_sample_id="", language=a["language"],
                                native_label=a["label"], task_group=a["group"], stratum=cell,
                                normalized_prediction=a["prediction"], lexical_prediction=b["prediction"]))
    chosen = []
    for cell, count in (("normalized_only", 18), ("lexical_only", 18), ("both_wrong", 12), ("both_correct", 12)):
        chosen.extend(stratified(cells[cell], count))
    return chosen


def collisions():
    candidates = []
    with (ROOT / "results/revision_v2/collisions/mixed_bucket_examples.jsonl").open() as handle:
        for line in handle:
            row = json.loads(line)
            if row["representation"] != "full70" or len(row["examples"]) < 2:
                continue
            first, second = row["examples"][:2]
            if first[1] == second[1]:
                continue
            candidates.append(dict(case_id=f"qual/collision/{row['dataset']}/{first[0]}/{second[0]}",
                                   source="collision", dataset=row["dataset"], sample_id=first[0], paired_sample_id=second[0],
                                   language=first[2], native_label=first[1], task_group=first[3],
                                   stratum="mixed_label_exact_vector", normalized_prediction="", lexical_prediction=""))
    RNG.shuffle(candidates)
    return candidates[:20]


def retrieval():
    groups = defaultdict(dict)
    with (ROOT / "results/retrieval/per_query.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            if row["method"] in {"normalized", "token_tfidf"}:
                groups[(row["dataset"], row["query"])][row["method"]] = row
    cells = defaultdict(list)
    for (dataset, sample), methods in groups.items():
        if len(methods) != 2:
            continue
        a, b = methods["normalized"], methods["token_tfidf"]
        diff = float(a["rr"]) - float(b["rr"])
        cell = "normalized_better" if diff > 0 else "lexical_better" if diff < 0 else "tie"
        cells[(dataset, cell)].append(dict(case_id=f"qual/retrieval/{dataset}/{sample}", source="retrieval",
                                          dataset=dataset, sample_id=sample, paired_sample_id="", language="",
                                          native_label="", task_group=a["group"], stratum=cell,
                                          normalized_prediction=a["rr"], lexical_prediction=b["rr"]))
    chosen = []
    for dataset in ("debugbench", "quixbugs"):
        for cell, count in (("normalized_better", 5), ("lexical_better", 5)):
            pool = cells[dataset, cell]
            RNG.shuffle(pool)
            chosen.extend(pool[:count])
    return chosen


def repair():
    groups = defaultdict(dict)
    with (ROOT / "results/repair/per_task.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            if row["method"] in {"normalized", "none"}:
                groups[row["sample_id"]][row["method"]] = row
    cells = defaultdict(list)
    for sample, methods in groups.items():
        if len(methods) != 2:
            continue
        a, b = methods["normalized"], methods["none"]
        na, nb = int(a["passed"]), int(b["passed"])
        cell = "none_only" if nb and not na else "retrieval_only" if na and not nb else "both_pass_some" if na and nb else "both_fail"
        cells[cell].append(dict(case_id=f"qual/repair/{sample}", source="repair", dataset="humanevalfix",
                                sample_id=sample, paired_sample_id="", language="python", native_label="",
                                task_group=a["group"], stratum=cell,
                                normalized_prediction=a["pass_at_1"], lexical_prediction=b["pass_at_1"]))
    chosen = []
    for cell in ("none_only", "retrieval_only", "both_pass_some", "both_fail"):
        RNG.shuffle(cells[cell])
        chosen.extend(cells[cell][:5])
    return chosen


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = classification("debugbench") + classification("codenet") + collisions() + retrieval() + repair()
    ids = set()
    unique = []
    for row in rows:
        if row["case_id"] not in ids:
            unique.append(row)
            ids.add(row["case_id"])
    with (ROOT / "qualitative_cases.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(unique[0]))
        writer.writeheader()
        writer.writerows(unique)
    with (ROOT / "qualitative_case_provenance.jsonl").open("w") as handle:
        for row in unique:
            handle.write(json.dumps({**row, "selection_seed": 20261208, "interpretation_status": "pending"}) + "\n")
    print(json.dumps({"n": len(unique), "sources": {k: sum(r["source"] == k for r in unique) for k in {r["source"] for r in unique}}}))


if __name__ == "__main__":
    main()
