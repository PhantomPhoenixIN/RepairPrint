"""Generate prompt-ablation table from graded candidate and task artifacts."""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / "results/revision_v2/prompt_ablation"
scores = {r["method"]: r for r in csv.DictReader((DIR / "downstream_repair_results.csv").open())}
tokens = {r["method"]: r for r in csv.DictReader((DIR / "prompt_diagnostics.csv").open())}
methods = [("none", "No example"), ("neutral_length", "Neutral matched length"),
           ("normalized_pair", "Retrieved buggy/fixed pair"), ("buggy_only", "Retrieved buggy source"),
           ("fixed_only", "Retrieved fixed source"), ("diff_only", "Retrieved diff"),
           ("observations_only", "Retrieved observations")]
assert set(scores) == set(tokens) == {key for key, _ in methods}
lines = [r"\begin{table}[t]", r"\centering\scriptsize", r"\setlength{\tabcolsep}{4pt}",
         r"\caption{Exploratory Python prompt-content ablation on 164 paired tasks, five candidates each, under the same Qwen generator and isolated tests. Prompt tokens are means. The neutral text is within one token of the pair prompt per task.}",
         r"\label{tab:revision-prompt}", r"\begin{tabular}{lrrr}",
         r"\toprule Prompt arm & Input tokens & pass@1 & pass@5 \\", r"\midrule"]
for key, name in methods:
    lines.append(f"{name} & {float(tokens[key]['mean_prompt_tokens']):.0f} & "
                 f"{float(scores[key]['pass_at_1']):.3f} & {float(scores[key]['pass_at_5']):.3f} " + r"\\")
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
(ROOT / "paper/revision_prompt_table.tex").write_text("\n".join(lines) + "\n")
