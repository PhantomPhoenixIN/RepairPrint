"""Task-group paired uncertainty and relevance-density diagnostics for v1 retrieval."""

from collections import defaultdict
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/revision_v2/retrieval_analysis"
OUT.mkdir(parents=True, exist_ok=True)
rows = list(csv.DictReader((ROOT / "results/retrieval/per_query.csv").open()))
metrics = ("rr", "ap", "recall_at_1", "recall_at_5", "recall_at_10")
summary, effects = [], []
rng = np.random.default_rng(20261208)
for dataset in sorted({r["dataset"] for r in rows}):
    subset = [r for r in rows if r["dataset"] == dataset]
    queries = sorted({r["query"] for r in subset})
    mapping = {(r["query"], r["method"]): r for r in subset}
    assert len(mapping) == len(queries) * 3
    groups = defaultdict(list)
    for query in queries:
        row = mapping[query, "normalized"]
        groups[row["group"]].append(query)
    group_ids = sorted(groups)
    diagnostics = [mapping[q, "normalized"] for q in queries]
    for method in ("normalized", "token_tfidf", "random"):
        summary.append(dict(dataset=dataset, method=method, queries=len(queries),
                            task_groups=len(group_ids), zero_relevant_queries=sum(int(r["n_relevant"]) == 0 for r in diagnostics),
                            mean_gallery_size=float(np.mean([int(r["n_gallery"]) for r in diagnostics])),
                            mean_relevance_density=float(np.mean([int(r["n_relevant"]) / int(r["n_gallery"]) for r in diagnostics])),
                            **{f"mean_{metric}": float(np.mean([float(mapping[q, method][metric]) for q in queries]))
                               for metric in metrics}))
    for reference in ("token_tfidf", "random"):
        for metric in metrics:
            difference = {q: float(mapping[q, "normalized"][metric]) - float(mapping[q, reference][metric])
                          for q in queries}
            observed = float(np.mean(list(difference.values())))
            bootstrap = []
            for _ in range(5000):
                sampled_groups = rng.choice(group_ids, size=len(group_ids), replace=True)
                sampled = [difference[q] for group in sampled_groups for q in groups[group]]
                bootstrap.append(np.mean(sampled))
            lower, upper = np.quantile(bootstrap, (.025, .975))
            effects.append(dict(dataset=dataset, metric=metric, method="normalized", reference=reference,
                                queries=len(queries), task_groups=len(group_ids), paired_delta=observed,
                                lower_95=float(lower), upper_95=float(upper), bootstrap_replicates=5000))
for filename, data in (("summary.csv", summary), ("paired_differences.csv", effects)):
    with (OUT / filename).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
print([(r["dataset"], r["reference"], round(r["paired_delta"], 3),
        round(r["lower_95"], 3), round(r["upper_95"], 3)) for r in effects if r["metric"] == "rr"])
