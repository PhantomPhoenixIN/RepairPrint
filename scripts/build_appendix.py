"""Generate the artifact-backed appendix included by paper/main.tex."""

from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from statistics import mean

from repairprint.representation import FAMILIES, REQUIRES


ROOT = Path(__file__).resolve().parents[1]


def read_csv(path):
    with (ROOT / path).open(newline="") as handle:
        return list(csv.DictReader(handle))


def esc(value):
    return str(value).replace("&", r"\&").replace("_", r"\_").replace("%", r"\%")


def table(lines, headers, rows, widths):
    lines.extend([r"\begin{longtable}{" + widths + "}", r"\toprule " + " & ".join(headers) + r"\\\midrule", r"\endfirsthead",
                  r"\toprule " + " & ".join(headers) + r"\\\midrule", r"\endhead"])
    lines.extend(" & ".join(esc(x) for x in row) + r"\\" for row in rows)
    lines.extend([r"\bottomrule", r"\end{longtable}"])


def run():
    lines = [r"\section*{Appendix A. Data and analysis scope}",
             "The main paper interprets source observations under native benchmark labels. This appendix records the registry and selected tabular outputs; it does not extend the claims or introduce new tests."]
    pub = read_csv("data/processed/public/dataset_statistics.csv")
    cn = read_csv("data/processed/codenet/dataset_statistics.csv")
    lines.append(r"\subsection*{A.1 Processed source counts}")
    table(lines, ["Dataset", "Language", "Records"],
          [(r["dataset"], r["language"], r["n"]) for r in pub + cn], "lll")
    lines.extend([r"\section*{B. Source observation registry}",
                  "The 70 coordinates are source counts or parser-validity flags. Languages listed here indicate syntactic support in the extractor, not validated semantic equivalence. An unsupported coordinate is missing, while a supported coordinate absent from a valid parse is zero. The primary linear model retains at most 45 coordinates selected on each training partition."])
    table(lines, ["Coordinate", "Family", "Supported languages"],
          [(name, family, ", ".join(sorted(REQUIRES.get(name, ("python", "java", "c", "cpp")))))
           for name, family in FAMILIES.items()],
          r"p{0.32\textwidth}p{0.18\textwidth}p{0.40\textwidth}")
    lines.extend([r"\section*{C. Grouped classification results}",
                  "The following rows are the five predeclared task-component holdouts, with the same eligible population for normalized and lexical models within each cohort. Values are macro-F1."])
    rs = []
    for cohort in ("debugbench", "codenet"):
        source = read_csv(f"results/{cohort}/multiseed_results.csv")
        for seed in (42, 123, 2026, 3407, 7777):
            subset = {r["method"]: r for r in source if r["protocol"] == "grouped" and int(r["seed"]) == seed}
            rs.append((cohort, seed, subset["normalized"]["n_test"],
                       f'{float(subset["normalized"]["macro_f1"]):.3f}',
                       f'{float(subset["token_tfidf"]["macro_f1"]):.3f}'))
    table(lines, ["Cohort", "Seed", "Test rows", "Normalized", "TF-IDF"], rs, "lrrrr")
    lines.extend([r"\section*{D. Frozen encoder comparisons}",
                  "All encoder rows use frozen embeddings followed by the same fixed logistic-regression learner. The table gives five-seed grouped mean macro-F1 at each context length. It does not evaluate fine-tuning."])
    erows = []
    for cohort in ("public", "codenet"):
        for model in json.loads((ROOT / "configs/experiments/encoders.json").read_text()):
            metrics = read_csv(f"results/encoders/{cohort}_{model}/metrics.csv")
            for length in (256, 512):
                subset = [float(r["macro_f1"]) for r in metrics if r["protocol"] == "grouped" and int(r["context"]) == length]
                erows.append((cohort, model, length, f"{mean(subset):.3f}"))
    table(lines, ["Cohort", "Encoder", "Tokens", "Macro-F1"], erows, "llrr")
    lines.extend([r"\section*{E. Repair generation and validation}",
                  "The frozen Python generator is Qwen2.5-Coder-1.5B-Instruct at pinned revision 2e1fd397ee46e1388853d2af2c993145b0f1098a. Each query has five samples per method, temperature 0.2, top-p 0.95, one retrieved example when applicable, and a maximum of 512 output tokens. The table below gives candidate statuses for the 164 eligible Python tasks. The revised networkless sandbox validates a further 160 C++ and 154 Java tasks; 14 canonical compile failures remain excluded. A separate DeepSeek-Coder-6.7B-Instruct run covers the same 164 Python tasks."])
    status = defaultdict(Counter)
    import pyarrow.parquet as pq
    for row in pq.read_table(ROOT / "results/repair/predictions.parquet", columns=["method", "status"]).to_pylist():
        status[row["method"]][row["status"]] += 1
    table(lines, ["Method", "Passed", "Test failure", "Compile failure", "Timeout"],
          [(method, counts["passed"], counts["test_failure"], counts["compile_failure"], counts["timeout"])
           for method, counts in status.items()], "lrrrr")
    lines.append(r"\subsection*{E.1 Paired repair coverage across languages and generators}")
    qwen = read_csv("results/repair/downstream_repair_results.csv")
    multilingual = read_csv("results/revision_v2/repair_multilingual/per_language_results.csv")
    deepseek = read_csv("results/revision_v2/repair_deepseek/downstream_repair_results.csv")
    repair_rows = [("Qwen", "python", row["method"], row["queries"], f'{float(row["pass_at_1"]):.3f}')
                   for row in qwen if row["method"] in ("none", "normalized")]
    repair_rows += [("Qwen", row["language"], row["method"], row["tasks"], f'{float(row["pass_at_1"]):.3f}')
                    for row in multilingual if row["method"] in ("none", "normalized")]
    repair_rows += [("DeepSeek", "python", row["method"], row["queries"], f'{float(row["pass_at_1"]):.3f}')
                    for row in deepseek if row["method"] in ("none", "normalized")]
    table(lines, ["Generator", "Language", "Arm", "Tasks", "pass@1"], repair_rows, "lllrr")
    lines.extend([r"\section*{F. Reference audit}",
                  "The main bibliography contains 39 cited works, of which 31 are journal articles. All publication years are 2021--2026. DOI-backed entries were checked against Crossref publication metadata; the three conference entries without a DOI in this bibliography were checked against their official publication pages."])
    (ROOT / "paper/appendix_content.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    run()
