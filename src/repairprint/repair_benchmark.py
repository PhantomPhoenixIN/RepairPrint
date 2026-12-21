"""Freeze executable HumanEvalFix tasks before inference and score committed repairs."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import time

import pyarrow.parquet as pq

from .data import ROOT, atomic_json, parquet
from .experiments import save
from .sandbox import preflight, test_program

STAGES = ROOT / "data/processed/repair"
RESULT = ROOT / "results/repair"

def tasks():
    for language in ("python", "java", "cpp"):
        rows = pq.read_table(ROOT / f"data/raw/humanevalpack-{language}.parquet").to_pylist()
        for row in rows:
            yield dict(sample_id="humanevalfix/" + row["task_id"], language=language,
                       task=row["task_id"].split("/")[-1], tests=row["test"], setup=row["test_setup"],
                       entry_point=row["entry_point"], specification=row["docstring"],
                       declaration=row["declaration"], label=row["bug_type"],
                       buggy=row["declaration"] + row["buggy_solution"],
                       fixed=row["declaration"] + row["canonical_solution"])

def run_test(task, program):
    return test_program(task["language"], program, task["tests"], task["setup"], task["entry_point"])

def verify(task):
    fixed = run_test(task, task["fixed"])
    buggy = run_test(task, task["buggy"]) if fixed == "passed" else "not_run"
    return dict(task, fixed_result=fixed, buggy_result=buggy,
                eligible=fixed == "passed" and buggy in {"compile_failure", "test_failure", "timeout"})

def freeze():
    preflight()
    STAGES.mkdir(parents=True, exist_ok=True)
    RESULT.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=int(os.getenv("NCPUS", "1"))) as pool:
        verified = []
        for row in pool.map(verify, tasks()):
            verified.append(row)
            if len(verified) % 16 == 0:
                print("verified", len(verified), flush=True)
    parquet(STAGES / "verified.parquet", verified)
    counts = Counter((row["language"], row["fixed_result"], row["buggy_result"]) for row in verified)
    save(RESULT / "benchmark_validation.csv", [
        dict(language=language, fixed_result=fixed, buggy_result=buggy, count=n)
        for (language, fixed, buggy), n in sorted(counts.items())
    ])
    atomic_json(STAGES / "receipt.json", {"n": len(verified), "eligible": sum(row["eligible"] for row in verified)})

if __name__ == "__main__":
    freeze()
