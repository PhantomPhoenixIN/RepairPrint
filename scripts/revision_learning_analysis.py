"""Summarize nested learning curves without treating subset draws as new holdouts."""

from collections import defaultdict
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / "results/revision_v2/learning_curve"
rows = list(csv.DictReader((DIR / "per_seed.csv").open()))
assert len(rows) == 350 and all(r["status"] == "complete" for r in rows)
assert len({r["holdout_seed"] for r in rows}) == 5
assert len({r["subset_seed"] for r in rows}) == 5

groups = defaultdict(list)
for row in rows:
    groups[(float(row["fraction"]), row["method"], row["holdout_seed"])].append(row)
summary = []
for fraction in sorted({float(r["fraction"]) for r in rows}):
    for method in ("normalized", "token_tfidf"):
        holdout_means = np.array([
            np.mean([float(r["macro_f1"]) for r in groups[fraction, method, seed]])
            for seed in sorted({r["holdout_seed"] for r in rows})
        ])
        selected = [r for r in rows if float(r["fraction"]) == fraction and r["method"] == method]
        summary.append(dict(fraction=fraction, method=method,
                            mean_macro_f1=float(holdout_means.mean()),
                            sd_of_holdout_means=float(holdout_means.std(ddof=1)),
                            min_macro_f1=float(holdout_means.min()),
                            max_macro_f1=float(holdout_means.max()),
                            mean_train_records=float(np.mean([int(r["n_train_records"]) for r in selected])),
                            mean_train_tasks=float(np.mean([int(r["n_train_tasks"]) for r in selected])),
                            min_class_coverage=min(int(r["train_class_coverage"]) for r in selected),
                            holdouts=5, nested_subset_draws_per_holdout=5))
with (DIR / "summary.csv").open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
    writer.writeheader()
    writer.writerows(summary)

fig, ax = plt.subplots(figsize=(5.7, 3.4))
for method, label, color, marker in (("normalized", "RepairPrint", "#0072B2", "o"),
                                     ("token_tfidf", "Token TF-IDF", "#D55E00", "s")):
    subset = [r for r in summary if r["method"] == method]
    ax.errorbar([r["fraction"] * 100 for r in subset],
                [r["mean_macro_f1"] for r in subset],
                yerr=[r["sd_of_holdout_means"] for r in subset],
                label=label, color=color, marker=marker, linewidth=1.7, capsize=2.5)
ax.set(xlabel="Training task components (%)", ylabel="Held-out macro-$F_1$", ylim=(0, .44))
ax.set_xticks([1, 5, 10, 25, 50, 75, 100])
ax.grid(axis="y", alpha=.25)
ax.legend(frameon=False)
fig.tight_layout()
for extension in ("pdf", "svg", "png"):
    fig.savefig(ROOT / "paper/figures" / f"revision_learning_curve.{extension}", dpi=220)
plt.close(fig)
print(DIR / "summary.csv")
