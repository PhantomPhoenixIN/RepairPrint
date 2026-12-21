"""Generate the five-seed learner table directly from v2 result rows."""

from collections import defaultdict
import csv
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
rows = list(csv.DictReader((ROOT / "results/revision_v2/nonlinear_learners/per_seed.csv").open()))
assert len(rows) == 25
groups = defaultdict(list)
for row in rows:
    groups[row["learner"]].append(float(row["macro_f1"]))
names = {"logistic": "Logistic regression", "linear_svm": "Linear SVM",
         "random_forest": "Random forest", "hist_gradient_boosting": "Histogram gradient boosting",
         "compact_mlp": "Compact MLP"}
lines = [r"\begin{table}[t]", r"\centering\small",
         r"\caption{Exploratory fixed-configuration learners on the same selected RepairPrint coordinates and five DebugBench grouped splits. Entries are mean macro-$F_1$ (seed standard deviation). No learner was tuned on the test partitions.}",
         r"\label{tab:revision-learners}", r"\begin{tabular}{lr}", r"\toprule Learner & Macro-$F_1$ \\", r"\midrule"]
for key in names:
    values = groups[key]
    assert len(values) == 5
    lines.append(f"{names[key]} & {mean(values):.3f} ({stdev(values):.3f}) " + r"\\")
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
(ROOT / "paper/revision_nonlinear_table.tex").write_text("\n".join(lines) + "\n")
