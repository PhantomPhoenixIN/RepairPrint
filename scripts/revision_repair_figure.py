"""Vector figure for paired no-example versus normalized repair outcomes."""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper/figures"
OUT.mkdir(parents=True, exist_ok=True)


def read(path):
    return list(csv.DictReader((ROOT / path).open()))


python = {r["method"]: float(r["pass_at_1"]) for r in read("results/repair/downstream_repair_results.csv")}
multi = {(r["language"], r["method"]): float(r["pass_at_1"])
         for r in read("results/revision_v2/repair_multilingual/per_language_results.csv")}
effect = {r["language"]: r for r in read("results/revision_v2/repair_multilingual/per_language_paired_differences.csv")
          if r["reference"] == "none"}
py_effect = next(r for r in read("results/repair/paired_differences.csv") if r["method"] == "normalized" and r["reference"] == "none")
languages = ["Python (v1)", "C++ (v2)", "Java (v2)"]
none = [python["none"], multi["cpp", "none"], multi["java", "none"]]
normalized = [python["normalized"], multi["cpp", "normalized"], multi["java", "normalized"]]
delta = [float(py_effect["delta"]), float(effect["cpp"]["paired_delta"]), float(effect["java"]["paired_delta"])]
low = [float(py_effect["lower_95"]), float(effect["cpp"]["lower_95"]), float(effect["java"]["lower_95"])]
high = [float(py_effect["upper_95"]), float(effect["cpp"]["upper_95"]), float(effect["java"]["upper_95"])]

plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42, "svg.fonttype": "none"})
fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.4), gridspec_kw={"width_ratios": [1.05, 1]})
y = np.arange(3)
axes[0].plot(none, y, "o", color="#0072B2", label="No example", markersize=5)
axes[0].plot(normalized, y, "s", color="#D55E00", label="RepairPrint retrieval", markersize=5)
for i in range(3):
    axes[0].plot([normalized[i], none[i]], [i, i], color="#999999", linewidth=1, zorder=0)
axes[0].set(yticks=y, yticklabels=languages, xlabel="Estimated pass@1", xlim=(0.1, 0.65))
axes[0].invert_yaxis()
axes[0].legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(.5, 1.24), ncol=2)
axes[0].grid(axis="x", alpha=.2)
axes[1].axvline(0, color="black", linewidth=.8)
axes[1].errorbar(delta, y, xerr=[np.array(delta) - np.array(low), np.array(high) - np.array(delta)],
                 fmt="o", color="#D55E00", capsize=2, markersize=4)
axes[1].set(yticks=y, yticklabels=[], xlabel="Paired pass@1 difference", xlim=(-.24, .02))
axes[1].invert_yaxis()
axes[1].grid(axis="x", alpha=.2)
fig.tight_layout(pad=.5, w_pad=1.5)
fig.savefig(OUT / "revision_repair_by_language.pdf", bbox_inches="tight")
fig.savefig(OUT / "revision_repair_by_language.svg", bbox_inches="tight")
fig.savefig(OUT / "revision_repair_by_language.png", dpi=200, bbox_inches="tight")
plt.close(fig)
