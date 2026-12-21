"""Generate the revision collision table from machine-readable results."""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
rows = list(csv.DictReader((ROOT / "results/revision_v2/collisions/summary.csv").open()))
lines = [
    r"\begin{table}[t]",
    r"\centering\small",
    r"\caption{Exact-vector collisions and empirical sample oracle accuracy. Mixed is the fraction of programs in buckets containing more than one native label.} \label{tab:revision-collisions}",
    r"\begin{tabular}{llrrr}",
    r"\toprule Dataset & Vector & Buckets & Mixed & $A^*_{\rm sample}$ \\",
    r"\midrule",
]
for r in rows:
    name = "DebugBench" if r["dataset"] == "debugbench" else "CodeNet"
    vector = "70" if r["representation"] == "full70" else "45"
    lines.append(f'{name} & {vector} & {int(r["buckets"]):,} & {float(r["mixed_label_program_fraction"]):.3f} & {float(r["empirical_oracle_accuracy"]):.3f} \\\\')
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
(ROOT / "paper/revision_collision_table.tex").write_text("\n".join(lines) + "\n")
