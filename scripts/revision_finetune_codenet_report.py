"""Verify five CodeNet fine-tuning receipts and render the manuscript result."""
import csv
import json
from pathlib import Path
from statistics import mean, stdev

from sklearn.metrics import f1_score
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/revision_v2/finetuned_codebert_codenet"
PAPER = ROOT / "paper/revision_finetuned_codenet_table.tex"

rows = []
model_hashes = set()
all_statuses = pq.read_table(ROOT / "data/processed/codenet/records.parquet",
                             columns=["dataset_id", "execution_status"]).to_pylist()
labels = sorted({r["execution_status"] for r in all_statuses
                 if r["dataset_id"] == "codenet" and r["execution_status"]})
for seed in (42, 123, 2026, 3407, 7777):
    folder = OUT / f"seed_{seed}"
    receipt = json.loads((folder / "receipt.json").read_text())
    predictions = list(csv.DictReader((folder / "predictions.csv").open(newline="")))
    if receipt["seed"] != seed or receipt["cohort"] != "codenet":
        raise AssertionError("wrong cohort or seed")
    if len(predictions) != receipt["test_rows"] or len({r["sample_id"] for r in predictions}) != len(predictions):
        raise AssertionError("missing or duplicated test predictions")
    replay = f1_score([r["target"] for r in predictions],
                      [r["prediction"] for r in predictions],
                      labels=labels, average="macro", zero_division=0)
    if abs(replay - receipt["test_macro_f1"]) > 1e-12:
        raise AssertionError("test metric does not replay")
    model_hashes.add(receipt["model_sha256"])
    rows.append(dict(seed=seed, test_rows=len(predictions), best_epoch=receipt["best_epoch"],
                     dev_macro_f1=receipt["best_dev_macro_f1"], test_macro_f1=replay))
if len(model_hashes) != 1:
    raise AssertionError("base model revisions differ across seeds")
with (OUT / "summary.csv").open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
average = mean(r["test_macro_f1"] for r in rows)
variation = stdev(r["test_macro_f1"] for r in rows)
lines = [
    "A separate five-seed CodeBERT fine-tuning check on the same grouped CodeNet status holdouts "
    "selects its checkpoint on group-disjoint development data. Its mean test macro-$\\fone$ is "
    f"{average:.3f} (standard deviation {variation:.3f}), compared with 0.197 for the frozen CodeBERT "
    "linear probe and 0.241 for token TF-IDF. Table~\\ref{tab:finetuned-codenet} shows each seed. "
    "This fixed three-epoch, one-learning-rate result changes the learner and representation together "
    "and does not establish the best achievable fine-tuned status classifier.",
    "",
    "\\begin{table}[t]",
    "\\centering\\small",
    "\\caption{Fine-tuned CodeBERT on grouped CodeNet status prediction. Epoch selection uses "
    "a group-disjoint development split within each training partition.}",
    "\\begin{tabular}{rrrr}",
    "\\toprule Seed & Test rows & Chosen epoch & Macro-$\\fone$\\\\\\midrule",
]
for row in rows:
    lines.append(f"{row['seed']} & {row['test_rows']:,} & {row['best_epoch']} & {row['test_macro_f1']:.3f}\\\\")
lines += ["\\bottomrule", "\\end{tabular}", "\\label{tab:finetuned-codenet}", "\\end{table}", ""]
PAPER.write_text("\n".join(lines))
print(json.dumps(dict(seeds=len(rows), mean_macro_f1=average, sd_macro_f1=variation), indent=2))
