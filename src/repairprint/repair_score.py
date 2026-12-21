"""Execute generation candidates, then summarize equal-budget task-level results."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from .data import ROOT, atomic_json, parquet
from .experiments import save
from .repair_benchmark import RESULT, STAGES, run_test, tasks
from .sandbox import preflight

def grade(job):
    task, candidate_file, grade_file = job
    with candidate_file.open("rb") as stream:
        identity = hashlib.file_digest(stream, "sha256").hexdigest()
    if grade_file.exists():
        rows = pq.read_table(grade_file).to_pylist()
        if rows and all(row["candidate_file_sha256"] == identity for row in rows):
            return rows
    candidates = pq.read_table(candidate_file).to_pylist()
    rows = []
    for candidate in candidates:
        code = candidate.pop("code")
        if candidate["sample_id"] != task["sample_id"]:
            raise ValueError("generated code and test task identity mismatch")
        outcome = run_test(task, code) if code.strip() else "empty_output"
        rows.append(dict(candidate, status=outcome, language=task["language"], group=task["task"],
                         candidate_file_sha256=identity))
    parquet(grade_file, rows)
    return rows

def aggregate(rows, methods, n, primary="normalized"):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["sample_id"], row["method"]].append(row)
    task_rows = []
    for (sample, method), candidates in sorted(grouped.items()):
        if sorted(r["sample"] for r in candidates) != list(range(n)):
            raise ValueError("unequal or duplicated candidate budget")
        candidates.sort(key=lambda r: r["sample"])
        passed = sum(r["status"] == "passed" for r in candidates)
        task_rows.append(dict(sample_id=sample, group=candidates[0]["group"], language=candidates[0]["language"],
                              method=method, n=n, passed=passed, first_success=int(candidates[0]["status"] == "passed"),
                              **{f"pass_at_{k}": 1 - math.comb(n - passed, k) / math.comb(n, k)
                                 for k in (1, 3, 5)}))
    samples = {r["sample_id"] for r in task_rows}
    if len(task_rows) != len(samples) * len(methods):
        raise ValueError("method comparison population mismatch")
    stats, effects = [], []
    random = np.random.default_rng(2026)
    for method in methods:
        subset = [r for r in task_rows if r["method"] == method]
        stats.append(dict(method=method, queries=len(subset), candidates=len(subset) * n,
                          **{metric: float(np.mean([r[metric] for r in subset]))
                             for metric in ("first_success", "pass_at_1", "pass_at_3", "pass_at_5")}))
    mapping = {(r["sample_id"], r["method"]): r for r in task_rows}
    for baseline in (["none", "neutral_length", "buggy_only", "fixed_only", "diff_only", "observations_only"]
                     if primary == "normalized_pair" else ["none", "lexical", "neural"]):
        if baseline not in methods:
            continue
        groups = defaultdict(list)
        for sample in sorted(samples):
            a, b = mapping[sample, primary], mapping[sample, baseline]
            groups[a["group"]].append(a["pass_at_1"] - b["pass_at_1"])
        clusters = [np.array(values) for values in groups.values()]
        sizes = np.asarray([len(group) for group in clusters])
        totals = np.asarray([group.sum() for group in clusters])
        boot = random.integers(0, len(clusters), size=(2000, len(clusters)))
        distribution = totals[boot].sum(axis=1) / sizes[boot].sum(axis=1)
        low, high = np.quantile(distribution, [.025, .975])
        effects.append(dict(method=primary, reference=baseline, endpoint="pass_at_1",
                            delta=totals.sum()/sizes.sum(), lower_95=low, upper_95=high, groups=len(clusters)))
    return task_rows, stats, effects

def run():
    preflight()
    stronger = os.getenv("REPAIRPRINT_STRONG_MODEL") == "1"
    config = json.loads((ROOT / "configs/experiments" / ("repair_deepseek_v2.json" if stronger
                                                               else "repair.json")).read_text())
    revision_v2 = os.getenv("REPAIRPRINT_REVISION_V2") == "1"
    ablation = os.getenv("REPAIRPRINT_PROMPT_ABLATION") == "1"
    if sum((revision_v2, ablation, stronger)) > 1:
        raise ValueError("revision scoring stages are separate")
    if stronger:
        cohort = {row["sample_id"]: row for row in pq.read_table(STAGES / "verified.parquet").to_pylist() if row["eligible"]}
        result_dir = ROOT / ("results/revision_v2/repair_deepseek" if os.getenv("REPAIRPRINT_FULL") == "1"
                             else "results/revision_v2/repair_deepseek_pilot")
        receipt_pattern = "repair_deepseek_v2_{}.json"
        methods = config["methods"]
        primary = "normalized"
    elif ablation:
        cohort = {row["sample_id"]: row for row in pq.read_table(STAGES / "verified.parquet").to_pylist() if row["eligible"]}
        result_dir = ROOT / "results/revision_v2/prompt_ablation"
        receipt_pattern = "repair_prompt_ablation_{}.json"
        methods = ["none", "neutral_length", "normalized_pair", "buggy_only", "fixed_only", "diff_only", "observations_only"]
        primary = "normalized_pair"
    elif revision_v2:
        validated = {row["sample_id"] for line in (ROOT / "results/revision_v2/benchmark/validation.jsonl").read_text().splitlines()
                     if (row := json.loads(line))["eligible"]}
        cohort = {row["sample_id"]: row for row in tasks() if row["sample_id"] in validated}
        result_dir = ROOT / ("results/revision_v2/repair_multilingual" if os.getenv("REPAIRPRINT_FULL") == "1"
                             else "results/revision_v2/repair_pilot")
        receipt_pattern = "repair_generation_v2_{}.json"
        methods = config["methods"]
        primary = "normalized"
    else:
        cohort = {row["sample_id"]: row for row in pq.read_table(STAGES / "verified.parquet").to_pylist() if row["eligible"]}
        result_dir = RESULT
        receipt_pattern = "repair_generation_{}.json"
        methods = config["methods"]
        primary = "normalized"
    cache = ROOT / ("cache/revision_v2/repair_deepseek_score" if stronger else
                    "cache/revision_v2/prompt_ablation_score" if ablation else
                    "cache/revision_v2/repair_score" if revision_v2 else "cache/repair_score")
    cache.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    for shard in (0, 1):
        receipt = json.loads((ROOT / "artifacts/jobs" / receipt_pattern.format(shard)).read_text())
        files = sorted((ROOT / receipt["paths"]).glob("*.parquet"))
        if len(files) != receipt["tasks"]:
            raise ValueError("generation receipt and committed shards disagree")
        for file in files:
            ids = set(pq.read_table(file, columns=["sample_id"]).column(0).to_pylist())
            if len(ids) != 1:
                raise ValueError("multiple queries in a generation shard")
            sample = next(iter(ids))
            jobs.append((cohort[sample], file, cache / f"{shard}-{file.name}"))
    rows = []
    with ProcessPoolExecutor(max_workers=int(os.getenv("NCPUS", "1"))) as pool:
        for i, result in enumerate(pool.map(grade, jobs), start=1):
            if i % 12 == 0:
                print("graded tasks", i, flush=True)
            rows.extend(result)
    task_rows, stats, effects = aggregate(rows, methods, config["candidate_count"], primary)
    parquet(result_dir / "predictions.parquet", rows)
    save(result_dir / "per_task.csv", task_rows)
    save(result_dir / "downstream_repair_results.csv", stats)
    save(result_dir / "paired_differences.csv", effects)
    atomic_json(result_dir / "receipt.json", {"queries": len(jobs), "candidates": len(rows),
                                                    "revision_v2": revision_v2, "prompt_ablation": ablation,
                                                    "stronger_model": stronger, "model_revision": config["model_revision"]})

if __name__ == "__main__":
    run()
