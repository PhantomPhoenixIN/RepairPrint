"""Vector LLMBugFix cohort-flow figure from the audited lineage receipt."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
counts = json.loads((ROOT / "results/revision_v2/provenance/llmbugfix_flow.json").read_text())["counts"]
stages = [
    ("Cleaned\ngenerations", counts["merged_cleaned_rows"]),
    ("Local one-case\nstatus judge", counts["with_status_rows"]),
    ("Five per\nstatus stratum", counts["selected_before_dedup"]),
    ("Final LLM\ncohort", counts["final_processed"]),
]
fig, ax = plt.subplots(figsize=(6.9, 1.55))
ax.set(xlim=(0, 8.2), ylim=(0, 2))
ax.axis("off")
for i, (title, count) in enumerate(stages):
    x = .12 + i * 2.05
    box = FancyBboxPatch((x, .58), 1.56, .9, boxstyle="round,pad=0.06,rounding_size=0.08",
                         edgecolor="#0072B2", facecolor="#EAF3F8", linewidth=1.1)
    ax.add_patch(box)
    ax.text(x + .78, 1.22, title, ha="center", va="center", fontsize=8)
    ax.text(x + .78, .76, f"{count:,}", ha="center", va="center", fontsize=9, fontweight="bold")
    if i < 3:
        ax.add_patch(FancyArrowPatch((x + 1.64, 1.03), (x + 2.0, 1.03), arrowstyle="-|>",
                                     mutation_scale=9, linewidth=1, color="#555555"))
for x, label in ((1.9, "2,682 no local test"), (3.96, "28,384 above cap"), (6.02, "220 exact duplicates")):
    ax.text(x, .28, label, ha="center", va="center", fontsize=7, color="#444444")
fig.tight_layout(pad=.1)
out = ROOT / "paper/figures"
out.mkdir(parents=True, exist_ok=True)
fig.savefig(out / "revision_llmbugfix_flow.pdf", bbox_inches="tight")
fig.savefig(out / "revision_llmbugfix_flow.svg", bbox_inches="tight")
fig.savefig(out / "revision_llmbugfix_flow.png", dpi=200, bbox_inches="tight")
plt.close(fig)
