"""Reconcile corrected-vector impacts without upgrading scientific claims."""

import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/revision_v2/extractor"


def rows(path):
    with (ROOT / path).open(newline="") as handle:
        return list(csv.DictReader(handle))


impact = json.loads((OUT / "construct_overlap_summary.json").read_text())
feature_receipts = {cohort: json.loads((ROOT / "data/processed_v2" / cohort / "receipt.json").read_text())
                    for cohort in ("public", "codenet")}
classification = {}
for cohort, dataset in (("public", "debugbench"), ("codenet", "codenet")):
    old = {(r["seed"], r["method"]): float(r["macro_f1"]) for r in rows(f"results/{dataset}/multiseed_results.csv")
           if r["protocol"] == "grouped"}
    new = [r for r in rows(f"results/revision_v2/classification_corrected/{dataset}/per_seed.csv")
           if r["method"] == "normalized_selected45"]
    classification[dataset] = [dict(seed=int(r["seed"]), frozen_macro_f1=old[r["seed"], "normalized"],
                                     corrected_macro_f1=float(r["macro_f1"]),
                                     delta=float(r["macro_f1"]) - old[r["seed"], "normalized"])
                               for r in new]
    if len(classification[dataset]) != 5:
        raise AssertionError(f"incomplete corrected classification for {dataset}")


def keyed(path, key):
    return {tuple(r[field] for field in key): r for r in rows(path)}


old_collision = keyed("results/revision_v2/collisions/summary.csv", ("dataset", "representation"))
new_collision = keyed("results/revision_v2/collisions_corrected/summary.csv", ("dataset", "representation"))
collisions = {}
for key in old_collision:
    before, after = old_collision[key], new_collision[key]
    collisions["/".join(key)] = dict(frozen_mixed_buckets=int(before["mixed_label_buckets"]),
                                      corrected_mixed_buckets=int(after["mixed_label_buckets"]),
                                      frozen_oracle_accuracy=float(before["empirical_oracle_accuracy"]),
                                      corrected_oracle_accuracy=float(after["empirical_oracle_accuracy"]))
old_retrieval = keyed("results/retrieval/cross_language_retrieval_results.csv", ("dataset", "method"))
new_retrieval = keyed("results/revision_v2/retrieval_corrected/summary.csv", ("dataset", "method"))
retrieval = {dataset: dict(frozen_mrr=float(old_retrieval[dataset, "normalized"]["rr"]),
                           corrected_mrr=float(new_retrieval[dataset, "normalized"]["rr"]))
             for dataset in ("debugbench", "quixbugs")}
selection = json.loads((ROOT / "results/revision_v2/repair_selection_corrected/receipt.json").read_text())["summary"]
repair = {cohort: json.loads((ROOT / "results/revision_v2/repair_corrected" / cohort / "receipt.json").read_text())
          for cohort in ("python_qwen", "multilingual_qwen", "python_deepseek", "prompt_ablation")}
gpu_audit_file = ROOT / "results/revision_v2/repair_selection_corrected/hybrid_gpu_receipt.json"
gpu_hybrid = json.loads(gpu_audit_file.read_text()) if gpu_audit_file.exists() else None
gpu_reconciliation_file = ROOT / "results/revision_v2/repair_selection_corrected/hybrid_gpu_reconciliation.json"
gpu_reconciliation = (json.loads(gpu_reconciliation_file.read_text())
                      if gpu_reconciliation_file.exists() else None)
if gpu_reconciliation is not None:
    if gpu_reconciliation["status"] != "complete":
        raise AssertionError("GPU hybrid selection reconciliation is incomplete")
    if gpu_hybrid is None:
        raise AssertionError("GPU reconciliation has no selection receipt")
    if gpu_reconciliation["checked_queries"] != sum(v["queries"] for v in gpu_hybrid.values()):
        raise AssertionError("GPU reconciliation query count disagrees with selection receipt")
    if gpu_reconciliation["changed_hybrid_selections"] != sum(v["changed_hybrid_examples"] for v in gpu_hybrid.values()):
        raise AssertionError("GPU reconciliation changed-selection count disagrees with receipt")
report = dict(status="correction impact computed; independent human validation and remaining controls open",
              corpus_impact=impact, feature_rebuilds=feature_receipts, classification=classification,
              collisions=collisions, retrieval=retrieval, normalized_repair_selection=selection)
report["corrected_repair"] = {cohort: {key: value[key] for key in
                               ("corrected_tasks", "corrected_candidates", "changed_pass_at_1")}
                               for cohort, value in repair.items()}
report["hybrid_gpu_selection_audit"] = gpu_hybrid
report["hybrid_gpu_reconciliation"] = gpu_reconciliation
(OUT / "downstream_impact.json").write_text(json.dumps(report, indent=2) + "\n")
lines = ["# Frozen v1 to corrected v2 impact report", "",
         "This is a machine-readable reconciliation. It does not certify the paper for submission.", "",
         "## Corpus feature changes", ""]
for cohort, receipt in feature_receipts.items():
    lines.append(f"- {cohort}: {receipt['rows']} rows; changed counts {receipt['changed']}.")
lines += ["", "## Grouped source-only macro-F1", ""]
for dataset, values in classification.items():
    before = sum(row["frozen_macro_f1"] for row in values) / len(values)
    after = sum(row["corrected_macro_f1"] for row in values) / len(values)
    lines.append(f"- {dataset}: frozen mean {before:.6f}; corrected mean {after:.6f}; delta {after-before:+.6f}.")
lines += ["", "## Exact-vector mixed-label buckets", ""]
for key, value in collisions.items():
    lines.append(f"- {key}: {value['frozen_mixed_buckets']} to {value['corrected_mixed_buckets']}.")
lines += ["", "## Native retrieval MRR", ""]
for dataset, value in retrieval.items():
    lines.append(f"- {dataset}: {value['frozen_mrr']:.6f} to {value['corrected_mrr']:.6f}.")
lines += ["", "## Normalized repair example selection", ""]
for cohort, value in selection.items():
    lines.append(f"- {cohort}: {value['changed_normalized_examples']} of {value['queries']} queries change example.")
lines += ["", "## Corrected repair scoring", ""]
for cohort, value in repair.items():
    lines.append(f"- {cohort}: {value['corrected_candidates']} regenerated and sandbox-graded candidates "
                 f"on {value['corrected_tasks']} tasks; pass@1 changes {value['changed_pass_at_1']}.")
if gpu_reconciliation is not None:
    lines += ["", "## GPU-precision hybrid selection reconciliation", "",
              f"- {gpu_reconciliation['checked_queries']} queries replayed; "
              f"{gpu_reconciliation['changed_hybrid_selections']} corrected selections; "
              f"{len(gpu_reconciliation['frozen_gpu_replay_mismatches'])} frozen replay mismatches; "
              f"{len(gpu_reconciliation['changed_without_matching_grades'])} changed selections without matching grades."]
lines += ["", "The independent human annotation, extended extractor fixtures, and several external controls remain open.", ""]
(OUT / "downstream_impact.md").write_text("\n".join(lines))
print(json.dumps({"classification": classification, "repair_selection": selection}, indent=2))
