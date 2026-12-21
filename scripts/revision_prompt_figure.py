"""Plot graded Python prompt ablation with a fixed colorblind-accessible palette."""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
rows = {r["method"]: r for r in csv.DictReader(
    (ROOT / "results/revision_v2/prompt_ablation/downstream_repair_results.csv").open())}
order = [("none", "No example"), ("neutral_length", "Neutral matched length"),
         ("normalized_pair", "Buggy/fixed pair"), ("buggy_only", "Buggy source"),
         ("fixed_only", "Fixed source"), ("diff_only", "Unified diff"),
         ("observations_only", "Source observations")]
colors = ["#0072B2", "#009E73", "#D55E00", "#CC79A7", "#CC79A7", "#CC79A7", "#56B4E9"]
fig, ax = plt.subplots(figsize=(6.1, 3.5))
values = [float(rows[key]["pass_at_1"]) for key, _ in order]
y = list(range(len(order)))
ax.barh(y, values, color=colors, height=.68)
ax.set_yticks(y, [label for _, label in order])
ax.invert_yaxis()
ax.set(xlabel="Estimated pass@1 on 164 paired Python tasks", xlim=(0, .65))
ax.axvline(values[0], linestyle="--", color="#333333", linewidth=1, label="No-example reference")
for index, value in enumerate(values):
    ax.text(value + .008, index, f"{value:.3f}", va="center", fontsize=8)
ax.grid(axis="x", alpha=.2)
ax.set_axisbelow(True)
fig.tight_layout()
for extension in ("pdf", "svg", "png"):
    fig.savefig(ROOT / "paper/figures" / f"revision_prompt_ablation.{extension}", dpi=220)
plt.close(fig)
