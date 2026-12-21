"""Securely grade one corrected-vector target candidate shard."""

import hashlib
import json
import os
from pathlib import Path

import pyarrow.parquet as pq

from repairprint.repair_benchmark import tasks
from repairprint.repair_score import grade
from repairprint.sandbox import preflight


ROOT = Path(__file__).resolve().parents[1]
ABLATION_METHODS = {"none", "neutral_length", "normalized_pair", "buggy_only",
                    "fixed_only", "diff_only", "observations_only"}
target = os.environ["REPAIRPRINT_TARGET_QUERY"]
model = os.environ["REPAIRPRINT_MODEL"]
method = os.environ.get("REPAIRPRINT_CORRECTED_METHOD", "normalized")
if method not in {"normalized", "hybrid", "ablation"}:
    raise ValueError(method)
slug = target.replace("/", "_")
base = ROOT / "cache/revision_v2/repair_corrected" / model / slug
candidate = base / (f"{method}/0/000000.parquet" if method in {"hybrid", "ablation"} else "0/000000.parquet")
if not candidate.exists():
    raise FileNotFoundError(candidate)
task = next(row for row in tasks() if row["sample_id"] == target)
preflight()
out = ROOT / "results/revision_v2/repair_corrected" / model / slug
if method in {"hybrid", "ablation"}:
    out = out / method
out.mkdir(parents=True, exist_ok=True)
grade_file = out / "grades.parquet"
rows = grade((task, candidate, grade_file))
expected = set(ABLATION_METHODS) - {"none"} if method == "ablation" else {method}
budget = 5 * len(expected)
if len(rows) != budget or {row["method"] for row in rows} != expected:
    raise AssertionError("targeted corrected grade has unexpected budget or arm")
receipt = dict(target=target, model=model, method=method, candidates=len(rows),
               candidate_file=str(candidate.relative_to(ROOT)),
               candidate_sha256=hashlib.sha256(candidate.read_bytes()).hexdigest(),
               grades_sha256=hashlib.sha256(grade_file.read_bytes()).hexdigest(),
               statuses={status: sum(row["status"] == status for row in rows)
                         for status in sorted({row["status"] for row in rows})})
(out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
print(json.dumps(receipt, indent=2))
