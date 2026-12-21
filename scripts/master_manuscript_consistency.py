"""Create an audit-corrected draft while preserving the existing manuscript."""
from decimal import Decimal, ROUND_HALF_UP
import csv
import logging
from pathlib import Path
import sys
import json

from master_research_audit import atomic_text, digest, save_csv, save_json

ROOT = Path(__file__).resolve().parents[1]


def rounded(value):
    return str(Decimal(value).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))


def main():
    logdir = ROOT / "logs/master_20261221"
    logdir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s RepairPrint_manuscript %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(logdir / "manuscript_consistency.log")])
    original = ROOT / "paper/main.tex"
    old_hash = digest(original)
    with (ROOT / "results/revision_v2/repair_multilingual/per_language_results.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    lookup = {(r["language"], r["method"]): r for r in rows}
    table = [r"\begin{table}[t]", r"\centering\small",
             r"\caption{Frozen revision-v2 Java/C++ repair: 154 eligible Java and 160 eligible C++ tasks, five candidates per method. Decimal values use round-half-up to three places. Success means passing the finite available suite.}",
             r"\label{tab:revision-multilingual-repair}", r"\begin{tabular}{llrrr}",
             r"\toprule Language & Method & First & pass@1 & pass@5 \\\midrule"]
    for language, label in (("cpp", "C++"), ("java", "Java")):
        for method in ("none", "random", "lexical", "neural", "normalized", "hybrid"):
            row = lookup[language, method]
            values = [rounded(row[key]) for key in ("first_success", "pass_at_1", "pass_at_5")]
            table.append(" & ".join([label, method] + values) + r" \\")
        if language == "cpp":
            table.append(r"\midrule")
    table.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    atomic_text(ROOT / "paper/revision_repair_table_master.tex", "\n".join(table) + "\n")
    qualitative = (ROOT / "paper/revision_qualitative.tex").read_text()
    outdated = "Defects4J documents the buggy and fixed revisions; its trigger\ntest has not been locally rerun in this revision."
    if qualitative.count(outdated) != 1:
        raise RuntimeError("Qualitative correction anchor differs")
    receipt = json.loads((ROOT / "results/revision_v3/external/defects4j_lang_historical_tests_combined.json").read_text())
    if receipt["bugs"] != 12 or receipt["reproduced"] != 12:
        raise RuntimeError("Historical trigger reproduction evidence incomplete")
    qualitative = qualitative.replace(outdated,
        "Defects4J documents the buggy and fixed revisions. The later historical\n"
        "trigger study reproduced a buggy failure and fixed pass for this bug;\n"
        "these selected-trigger results do not establish full-suite correctness.")
    atomic_text(ROOT / "paper/revision_qualitative_master.tex", qualitative)
    text = original.read_text()
    text = text.replace(r"\input{revision_repair_table}", r"\input{revision_repair_table_master}")
    text = text.replace(r"\input{revision_qualitative}", r"\input{revision_qualitative_master}")
    text = text.replace(r"\date{14 December 2026}", r"\date{21 December 2026 -- audit corrections; research revision incomplete}")
    anchor = "\\noindent\\textbf{Revision audit status (15 December 2026):}"
    begin = text.index(anchor)
    end = text.index("\n\n", begin)
    status = (r"\noindent\textbf{Revision audit status (21 December 2026):} "
              "Historical endpoints below retain their stated v1/v2 evidence versions; they are not pooled as a final extractor result. "
              "A fresh read-only replay verifies 32 frozen endpoints and corrected v2/v3 classification arithmetic. "
              "An independent Java count study finds unresolved definition discrepancies and a concrete primitive-float keyword bug. "
              "A separately versioned v4 candidate has a completed narrow count holdout and primary CodeNet propagation, while broader validation remains open. "
              "This audit-corrected draft is not submission-ready.")
    text = text[:begin] + status + text[end:]
    next_paragraph = "A separate, explicitly constructed sensitivity corpus"
    if text.count(next_paragraph) != 1:
        raise RuntimeError("RQ1 insertion anchor differs")
    additional = ("A new independent Java compiler-tree study selects 500 CodeNet programs before parsing, excluding the original annotation package. "
        "Of 482 programs accepted by both parsers, 6,838 of 7,230 counts agree across 15 specified coordinates, and 184 programs agree on all checked coordinates. "
        "Disagreements involve branch, assignment, try and numeric-literal counts; the first three include differences between the frozen grammar vocabulary and the oracle's broader or narrower definitions. "
        "Numeric review identifies a concrete error: Java's primitive \\texttt{float} type keyword is counted as a numeric literal through a shared Python node name. "
        "A separately versioned v4 candidate corrects only that count and its spans. A new hash-selected 500-program holdout, excluding the first sample, yields 492 programs accepted by both parsers; all 492 numeric counts match javac under the unchanged numeric definition. "
        "This is a one-coordinate Java validation, not full-registry or span validation. The v4 rebuild changes 193 buggy-source and 23 delta vectors in the 251,529-row CodeNet/LLMBugFix cache, while the public cache is byte-identical to v3.1. "
        "The five-seed selected-vector CodeNet macro-$\\fone$ changes from 0.143339 under v3.1 to 0.143291 under v4. "
        "Full-vector CodeNet mixed-label buckets change from 2,706 to 2,708. These narrowly corrected results remain separate from the frozen tables, and broader secondary-control and transfer propagation is incomplete.\n\n")
    text = text.replace(next_paragraph, additional + next_paragraph)
    text = text.replace("\\caption{Five-seed grouped macro-F1 means. Same native target and split are used within each cohort.}",
                        "\\caption{Frozen v1 five-seed grouped macro-F1 means. Same native target and split are used within each cohort; separately corrected results are identified in the text.}")
    atomic_text(ROOT / "paper/main_master.tex", text)
    if digest(original) != old_hash:
        raise RuntimeError("Original manuscript unexpectedly changed")
    out = ROOT / "results/master_20261221/17_manuscript"
    out.mkdir(parents=True, exist_ok=True)
    save_json(out / "audit_corrections.json", dict(original_source_sha256=old_hash,
        revised_source_sha256=digest(ROOT / "paper/main_master.tex"),
        changes=["New source/PDF stem; original manuscript unchanged", "Explicit historical extractor provenance", "Consistent half-up multilingual table rounding", "Stale Lang-6 trigger statement corrected from recorded v3 evidence", "Submission-incomplete status retained"],
        remaining="All scientific acceptance gates and full atomic claim audit remain open"))
    logging.info("RUN_STATUS=SUCCESS original unchanged; output=paper/main_master.tex")


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        logging.getLogger(__name__).exception("RUN_STATUS=FAILED")
        raise
