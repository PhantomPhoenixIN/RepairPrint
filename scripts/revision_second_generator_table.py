"""Build the second-generator repair table from graded task summaries."""

import csv
from pathlib import Path


root = Path(__file__).resolve().parents[1]
directory = root / "results/revision_v2/repair_deepseek"
scores = {row["method"]: row for row in csv.DictReader((directory / "downstream_repair_results.csv").open())}
effects = {row["reference"]: row for row in csv.DictReader((directory / "paired_differences.csv").open())}
assert set(scores) == {"none", "random", "lexical", "neural", "normalized", "hybrid"}
assert all(int(row["queries"]) == 164 and int(row["candidates"]) == 820 for row in scores.values())

lines = [
    r"\begin{table}[t]",
    r"\centering\small",
    r"\caption{Exploratory second-generator Python repair results. DeepSeek-Coder-6.7B-Instruct uses the same 164 tasks, six retrieval arms, five candidates per arm, and finite suites.}",
    r"\label{tab:second-generator}",
    r"\begin{tabular}{lrr}",
    r"\toprule Method & pass@1 & pass@5\\",
    r"\midrule",
]
for key, label in (("none", "No example"), ("random", "Random"), ("lexical", "Lexical"),
                   ("neural", "Neural"), ("normalized", "Normalized"), ("hybrid", "Hybrid")):
    row = scores[key]
    lines.append(f"{label} & {float(row['pass_at_1']):.3f} & {float(row['pass_at_5']):.3f}" + r"\\")
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
(root / "paper/revision_second_generator_table.tex").write_text("\n".join(lines) + "\n")
print("normalized minus none:", effects["none"])
