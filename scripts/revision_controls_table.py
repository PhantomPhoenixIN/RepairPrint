"""Generate exploratory DebugBench control table from five-seed artifacts."""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
values = defaultdict(list)
for row in csv.DictReader((ROOT / "results/revision_v2/classification_controls/per_seed.csv").open()):
    values[row["method"]].append(float(row["macro_f1"]))
order = [
    ("Normalized selected 45", "normalized_selected45"),
    ("Normalized full 70", "normalized_full70"),
    ("Common-language coordinates", "normalized_shared"),
    ("Without validity", "normalized_no_validity"),
    ("Without operators", "normalized_no_operators"),
    ("Validity only", "validity_only"),
    ("Missingness only", "missingness_only"),
    ("Language only", "language_only"),
    ("Raw AST, variance 45", "raw_ast_variance45"),
]
lines = [r"\begin{table}[t]", r"\centering\small",
         r"\caption{Exploratory DebugBench controls on the five original grouped splits. Values are mean macro-$F_1$ (seed standard deviation). The raw-AST 45-coordinate control uses training-only variance selection and is not a fully isolated normalization comparison.}",
         r"\label{tab:revision-controls}", r"\begin{tabular}{lr}", r"\toprule Representation & Macro-$F_1$ \\", r"\midrule"]
for label, key in order:
    v = values[key]
    if len(v) != 5:
        raise AssertionError(key)
    lines.append(f"{label} & {mean(v):.3f} ({stdev(v):.3f}) " + r"\\")
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
(ROOT / "paper/revision_controls_table.tex").write_text("\n".join(lines) + "\n")
