"""Analyze completed prompt-content ablation with task-level pairing."""

from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / "results/revision_v2/prompt_ablation"
tasks = list(csv.DictReader((DIR / "per_task.csv").open()))
grades = pq.read_table(DIR / "predictions.parquet",
                       columns=["sample_id", "method", "prompt_tokens", "demonstration_tokens", "raw_query_tokens",
                                "query_truncated", "tokens", "status"]).to_pylist()
if len({r["sample_id"] for r in tasks}) != 164 or len(grades) != 164 * 7 * 5:
    raise AssertionError("prompt-ablation population incomplete")
groups = defaultdict(list)
for row in grades:
    groups[row["method"]].append(row)
summary = []
for method, rows in sorted(groups.items()):
    counts = Counter(r["status"] for r in rows)
    summary.append(dict(method=method, candidates=len(rows), tasks=len({r["sample_id"] for r in rows}),
                        mean_prompt_tokens=float(np.mean([r["prompt_tokens"] for r in rows])),
                        mean_demonstration_tokens=float(np.mean([r["demonstration_tokens"] for r in rows])),
                        query_truncation_fraction=float(np.mean([r["query_truncated"] for r in rows])),
                        output_budget_hit_fraction=float(np.mean([r["tokens"] >= 512 for r in rows])),
                        passed=counts["passed"], test_failure=counts["test_failure"],
                        compile_failure=counts["compile_failure"], timeout=counts["timeout"]))
prompts = {(r["sample_id"], r["method"]): r["prompt_tokens"] for r in grades}
matched = [abs(prompts[sample, "neutral_length"] - prompts[sample, "normalized_pair"])
           for sample in {r["sample_id"] for r in grades}]
diagnostic = dict(tasks=len(matched), mean_abs_token_difference=float(np.mean(matched)),
                  max_abs_token_difference=max(matched), within_5_tokens=sum(v <= 5 for v in matched),
                  any_query_truncation=any(r["query_truncated"] for r in grades))
with (DIR / "prompt_diagnostics.csv").open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
    writer.writeheader()
    writer.writerows(summary)
(DIR / "length_matching.json").write_text(json.dumps(diagnostic, indent=2) + "\n")
print(json.dumps({"length_matching": diagnostic,
                  "pass_at_1": {r["method"]: float(r["pass_at_1"]) for r in csv.DictReader((DIR / "downstream_repair_results.csv").open())}}, indent=2))
