"""Generate multilingual repair table directly from task-level result summaries."""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
rows = list(csv.DictReader((ROOT / "results/revision_v2/repair_multilingual/per_language_results.csv").open()))
order = ("none", "random", "lexical", "neural", "normalized", "hybrid")
lines = [r"\begin{table}[t]", r"\centering\small",
         r"\caption{Revision v2 test-executed Java/C++ repair with the same five candidates per method. Canonical eligibility is 154/164 Java and 160/164 C++ tasks. Success means passing the available suite.}",
         r"\label{tab:revision-multilingual-repair}", r"\begin{tabular}{llrrr}",
         r"\toprule Language & Method & First & pass@1 & pass@5 \\", r"\midrule"]
for language in ("cpp", "java"):
    for method in order:
        row = next(r for r in rows if r["language"] == language and r["method"] == method)
        label = "C++" if language == "cpp" else "Java"
        lines.append(f'{label} & {method} & {float(row["first_success"]):.3f} & '
                     f'{float(row["pass_at_1"]):.3f} & {float(row["pass_at_5"]):.3f} ' + r"\\")
    if language == "cpp":
        lines.append(r"\midrule")
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
(ROOT / "paper/revision_repair_table.tex").write_text("\n".join(lines) + "\n")
