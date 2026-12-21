"""Build a traceable summary of the completed RepairPrint experiments."""

import csv
import hashlib
import json
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parents[2]


def rows(relative):
    with (ROOT / relative).open(newline="") as source:
        return list(csv.DictReader(source))


def value(number):
    return f"{float(number):.3f}"


def check_inputs():
    required = [
        "results/debugbench/receipt.json", "results/codenet/receipt.json",
        "results/retrieval/receipt.json", "results/secondary_public/receipt.json",
        "results/secondary_codenet/receipt.json",
        "results/repair/receipt.json", "results/repair/paired_differences.csv",
    ]
    required += [f"results/encoders/{cohort}_{model}/receipt.json"
                 for cohort in ("public", "codenet")
                 for model in json.loads((ROOT / "configs/experiments/encoders.json").read_text())]
    required += [f"artifacts/jobs/repair_generation_{shard}.json" for shard in (0, 1)]
    missing = [name for name in required if not (ROOT / name).is_file()]
    if missing:
        raise FileNotFoundError("Missing experiment outputs: " + ", ".join(missing))
    frozen = {name: digest for digest, name in
              (line.strip().split("  ", 1) for line in
               (ROOT / "artifacts/initial_protocol.sha256").read_text().splitlines())}
    changed = [name for name, digest in frozen.items()
               if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest]
    if changed:
        raise RuntimeError("Frozen protocol files changed: " + ", ".join(changed))


def run():
    check_inputs()
    lines = [
        "# RepairPrint experiment summary", "",
        "This report summarizes the frozen v1 analysis protocol. Dataset labels retain their native meanings; observed categories and outcomes do not establish human root causes.", "",
        "## Classification", "",
        "| Cohort | Method | Mean grouped holdout macro-F1 | Seeds |",
        "| --- | --- | ---: | ---: |",
    ]
    for cohort in ("debugbench", "codenet"):
        data = rows(f"results/{cohort}/multiseed_results.csv")
        for method in ("normalized", "token_tfidf", "prior", "raw_ast"):
            subset = [float(row["macro_f1"]) for row in data
                      if row["protocol"] == "grouped" and row["method"] == method]
            if subset:
                lines.append(f"| {cohort} | {method} | {value(mean(subset))} | {len(subset)} |")
    lines += ["", "The paired first-seed bootstrap contrasts are recorded in the source tables below.", "",
              "## Cross-language retrieval", "",
              "| Dataset | Method | MRR | Eligible / total queries | Zero relevant |",
              "| --- | --- | ---: | ---: | ---: |"]
    for row in rows("results/retrieval/cross_language_retrieval_results.csv"):
        lines.append(f'| {row["dataset"]} | {row["method"]} | {value(row["rr"])} | '
                     f'{row["eligible_queries"]} / {row["total_queries"]} | {row["zero_relevant"]} |')
    lines += ["", "## Test-executed repair", "",
              "| Retrieval method | Queries | Candidates | Estimated pass@1 |",
              "| --- | ---: | ---: | ---: |"]
    for row in rows("results/repair/downstream_repair_results.csv"):
        lines.append(f'| {row["method"]} | {row["queries"]} | {row["candidates"]} | {value(row["pass_at_1"])} |')
    lines += ["", "| Paired contrast | Pass@1 difference | 95% interval |",
              "| --- | ---: | ---: |"]
    for row in rows("results/repair/paired_differences.csv"):
        lines.append(f'| {row["method"]} − {row["reference"]} | {value(row["delta"])} | '
                     f'[{value(row["lower_95"])}, {value(row["upper_95"])}] |')
    lines += ["", "## Observed-status transfer", "",
              "| Protocol | Train | Test | Macro-F1 |", "| --- | ---: | ---: | ---: |"]
    for row in rows("results/secondary_codenet/observed_status_transfer.csv"):
        lines.append(f'| {row["protocol"]} | {row["n_train"]} | {row["n_test"]} | {value(row["macro_f1"])} |')
    lines += [
        "", "## Scope and limitations", "",
        "The frozen protocol states that H1, H3, H6, H8, and H9 require additional independent evidence for their full claims. This summary does not upgrade those claims.",
        "The repair evaluation used 164 eligible Python queries. The benchmark validation table shows that C++ and Java canonical solutions failed compilation in this environment; those languages are not represented in the repair endpoint.",
        "The full manuscript draft includes its technical appendix in paper/main.pdf. The paper bounds claims to the available evidence; independent validation of the broader H1, H3, H6, H8, and H9 claims remains future work.",
        "", "## Source tables", "",
        "- `results/debugbench/multiseed_results.csv` and `results/debugbench/statistical_significance.csv`",
        "- `results/codenet/multiseed_results.csv` and `results/codenet/statistical_significance.csv`",
        "- `results/retrieval/cross_language_retrieval_results.csv`",
        "- `results/secondary_public/results.csv`",
        "- `results/secondary_codenet/observed_status_transfer.csv` and `human_llm_effect_sizes.csv`",
        "- `results/repair/downstream_repair_results.csv`, `paired_differences.csv`, and `benchmark_validation.csv`",
        "", "Generated from experiment artifacts; values are rounded for display.", "",
    ]
    destination = ROOT / "paper/results_summary.md"
    temporary = destination.with_suffix(".tmp")
    temporary.write_text("\n".join(lines))
    temporary.replace(destination)
    print(destination)


if __name__ == "__main__":
    run()
