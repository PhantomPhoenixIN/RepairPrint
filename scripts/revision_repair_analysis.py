"""Language-specific paired summaries and prompt diagnostics for v2 repair."""

from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / "results/revision_v2/repair_multilingual"
task_rows = list(csv.DictReader((DIR / "per_task.csv").open()))
methods = sorted({r["method"] for r in task_rows})
languages = sorted({r["language"] for r in task_rows})
stats = []
for language in languages:
    for method in methods:
        rows = [r for r in task_rows if r["language"] == language and r["method"] == method]
        stats.append(dict(language=language, method=method, tasks=len(rows), candidates=5 * len(rows),
                          first_success=np.mean([float(r["first_success"]) for r in rows]),
                          pass_at_1=np.mean([float(r["pass_at_1"]) for r in rows]),
                          pass_at_3=np.mean([float(r["pass_at_3"]) for r in rows]),
                          pass_at_5=np.mean([float(r["pass_at_5"]) for r in rows])))
mapping = {(r["language"], r["sample_id"], r["method"]): r for r in task_rows}
effects = []
rng = np.random.default_rng(20261208)
for language in languages:
    samples = sorted({r["sample_id"] for r in task_rows if r["language"] == language})
    for reference in ("none", "random", "lexical", "neural", "hybrid"):
        differences = np.array([float(mapping[language, sample, "normalized"]["pass_at_1"])
                                - float(mapping[language, sample, reference]["pass_at_1"])
                                for sample in samples])
        boot = rng.integers(0, len(samples), size=(5000, len(samples)))
        distribution = differences[boot].mean(axis=1)
        low, high = np.quantile(distribution, (.025, .975))
        effects.append(dict(language=language, method="normalized", reference=reference,
                            task_groups=len(samples), paired_delta=float(differences.mean()),
                            lower_95=float(low), upper_95=float(high), bootstrap_replicates=5000))
prompt = defaultdict(lambda: {"prompt": [], "output": [], "statuses": Counter()})
for batch in pq.ParquetFile(DIR / "predictions.parquet").iter_batches(
        columns=["language", "method", "prompt_tokens", "tokens", "status"], batch_size=8192):
    for row in batch.to_pylist():
        key = (row["language"], row["method"])
        prompt[key]["prompt"].append(row["prompt_tokens"])
        prompt[key]["output"].append(row["tokens"])
        prompt[key]["statuses"][row["status"]] += 1
diagnostics = []
for (language, method), values in sorted(prompt.items()):
    diagnostics.append(dict(language=language, method=method, candidates=len(values["prompt"]),
                            mean_prompt_tokens=float(np.mean(values["prompt"])),
                            median_prompt_tokens=float(np.median(values["prompt"])),
                            maximum_prompt_tokens=max(values["prompt"]),
                            output_budget_hit_fraction=sum(v >= 512 for v in values["output"]) / len(values["output"]),
                            compile_failure_fraction=values["statuses"]["compile_failure"] / len(values["prompt"]),
                            test_failure_fraction=values["statuses"]["test_failure"] / len(values["prompt"])))


def write(name, rows):
    with (DIR / name).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


write("per_language_results.csv", stats)
write("per_language_paired_differences.csv", effects)
write("prompt_diagnostics.csv", diagnostics)
print(json.dumps({"tasks": {lang: next(r["tasks"] for r in stats if r["language"] == lang) for lang in languages},
                  "normalized_vs_none": [r for r in effects if r["reference"] == "none"]}, indent=2))
