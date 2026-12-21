"""Reconcile local LLMBugFix selection and document the status judge source."""

from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq

from repairprint.data import LANG, SYMPTOMS


ROOT = Path(__file__).resolve().parents[1]
BASE = Path("/home/swaminathanj/LLMBugFix/content/datasets")
WITH_STATUS = BASE / "merged_with_status.jsonl"
OUT = ROOT / "results/revision_v2/provenance"
OUT.mkdir(parents=True, exist_ok=True)
eligible = {"codenet:" + p for p in pq.read_table(ROOT / "data/processed/codenet/records.parquet",
                                                   columns=["problem_id", "dataset_id"]).to_pylist()
            if p["dataset_id"] == "codenet" for p in [p["problem_id"].split(":", 1)[-1]]}
counts = Counter()
strata = defaultdict(int)
selected_ids = set()
by_model = Counter()
by_status = Counter()
with WITH_STATUS.open() as handle:
    for line in handle:
        counts["with_status_rows"] += 1
        row = json.loads(line)
        problem = "codenet:" + row["problem_id"]
        code = row["llm_output_clean"]
        language = LANG.get(row["target_language"])
        if problem not in eligible or not language or not code or len(code) > 18000:
            counts["outside_joint_support_or_source_size"] += 1
            continue
        counts["joint_support_and_size"] += 1
        if not row["generation_model"]:
            counts["unknown_generator"] += 1
            continue
        counts["known_generator"] += 1
        key = (problem, language, row["generation_model"], row["status"])
        if strata[key] >= 5:
            counts["above_five_per_stratum"] += 1
            continue
        strata[key] += 1
        counts["selected_before_dedup"] += 1
        selected_ids.add("llmbugfix/" + row["sample_id"])
        by_model[row["generation_model"]] += 1
        by_status[SYMPTOMS.get(row["status"], "unmapped")] += 1
final_ids = {r["sample_id"] for r in pq.read_table(ROOT / "data/processed/codenet/records.parquet",
                                                    columns=["sample_id", "dataset_id"]).to_pylist()
             if r["dataset_id"] == "llmbugfix"}
counts["final_processed"] = len(final_ids)
counts["selected_not_final"] = len(selected_ids - final_ids)
counts["final_not_selected"] = len(final_ids - selected_ids)
counts["merged_cleaned_rows"] = sum(1 for _ in (BASE / "merged_cleaned.jsonl").open())
counts["missing_test_or_omitted_during_status_stage"] = counts["merged_cleaned_rows"] - counts["with_status_rows"]
receipt = {"counts": dict(counts), "by_model_selected_before_dedup": dict(by_model),
           "by_status_selected_before_dedup": dict(by_status),
           "judge_script": "/home/swaminathanj/LLMBugFix/content/files/merged_status.py",
           "judge_script_sha256": hashlib.sha256(Path("/home/swaminathanj/LLMBugFix/content/files/merged_status.py").read_bytes()).hexdigest(),
           "single_test_file": "/home/swaminathanj/TransRectify_New/NMT_Rectifier/content/datasets/problem_tests.json",
           "status_meaning": "one local input/output pair, language-specific timeout, no demonstrated parity with CodeNet official judge"}
(OUT / "llmbugfix_flow.json").write_text(json.dumps(receipt, indent=2) + "\n")
print(json.dumps(receipt["counts"], indent=2))
