"""Replay v1 claims from row-level artifacts without changing v1 outputs."""

from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from statistics import mean

import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/revision_v2/audit"


def csv_rows(path):
    with (ROOT / path).open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def macro_f1(counts, classes):
    scores = []
    for label in classes:
        tp = counts[label, label]
        predicted = sum(counts[truth, label] for truth in classes)
        actual = sum(counts[label, guess] for guess in classes)
        scores.append(2 * tp / (predicted + actual) if predicted + actual else 0.0)
    return mean(scores)


def classification(source):
    file = ROOT / f"results/{source}/predictions.parquet"
    counts = defaultdict(Counter)
    for batch in pq.ParquetFile(file).iter_batches(columns=["protocol", "seed", "method", "label", "prediction"], batch_size=65536):
        cols = batch.to_pydict()
        for protocol, seed, method, label, guess in zip(*(cols[k] for k in ("protocol", "seed", "method", "label", "prediction"))):
            if protocol == "grouped" and method in ("normalized", "token_tfidf"):
                counts[method, seed][label, guess] += 1
    official = {(r["method"], int(r["seed"])): float(r["macro_f1"])
                for r in csv_rows(f"results/{source}/multiseed_results.csv") if r["protocol"] == "grouped"}
    replay = []
    classes = json.loads((ROOT / f"results/{source}/receipt.json").read_text())["label_order"]
    for (method, seed), matrix in sorted(counts.items()):
        score = macro_f1(matrix, classes)
        claimed = official[method, seed]
        if abs(score - claimed) > 1e-12:
            raise AssertionError(f"{source}/{method}/{seed}: {score} != {claimed}")
        replay.append(dict(endpoint="macro_f1", dataset=source, method=method, seed=seed,
                           replayed=score, published=claimed, n=sum(matrix.values())))
    return replay


def retrieval():
    groups = defaultdict(list)
    for row in csv_rows("results/retrieval/per_query.csv"):
        groups[row["dataset"], row["method"]].append(float(row["rr"]))
    official = {(r["dataset"], r["method"]): r for r in csv_rows("results/retrieval/cross_language_retrieval_results.csv")}
    replay = []
    for (dataset, method), values in sorted(groups.items()):
        score = mean(values)
        row = official[dataset, method]
        if len(values) != int(row["eligible_queries"]) or abs(score - float(row["rr"])) > 1e-12:
            raise AssertionError(f"retrieval {dataset}/{method} mismatch")
        replay.append(dict(endpoint="mrr", dataset=dataset, method=method, seed=42,
                           replayed=score, published=float(row["rr"]), n=len(values)))
    return replay


def repair():
    groups = defaultdict(list)
    for row in csv_rows("results/repair/per_task.csv"):
        groups[row["method"]].append(float(row["pass_at_1"]))
    official = {r["method"]: r for r in csv_rows("results/repair/downstream_repair_results.csv")}
    replay = []
    for method, values in sorted(groups.items()):
        score = mean(values)
        row = official[method]
        if len(values) != int(row["queries"]) or abs(score - float(row["pass_at_1"])) > 1e-12:
            raise AssertionError(f"repair {method} mismatch")
        replay.append(dict(endpoint="pass_at_1", dataset="humanevalfix_python", method=method, seed=3407,
                           replayed=score, published=float(row["pass_at_1"]), n=len(values)))
    return replay


def matrices():
    second_receipt = json.loads((ROOT / "results/revision_v2/repair_deepseek/receipt.json").read_text())
    second_rows = csv_rows("results/revision_v2/repair_deepseek/downstream_repair_results.csv")
    if second_receipt["queries"] != 164 or second_receipt["candidates"] != 4920 or len(second_rows) != 6:
        raise AssertionError("second generator result is incomplete")
    gpu = json.loads((ROOT / "results/revision_v2/repair_selection_corrected/hybrid_gpu_reconciliation.json").read_text())
    if gpu["status"] != "complete" or gpu["checked_queries"] != 642 or gpu["changed_hybrid_selections"] != 5 or gpu["frozen_gpu_replay_mismatches"] or gpu["changed_without_matching_grades"]:
        raise AssertionError("GPU hybrid reconciliation is incomplete")
    codenet_finetune_ready = (ROOT / "results/revision_v2/finetuned_codebert_codenet/summary.csv").exists()
    finetune_evidence = "results/revision_v2/finetuned_codebert/summary.csv" + (";results/revision_v2/finetuned_codebert_codenet/summary.csv" if codenet_finetune_ready else "")
    finetune_limit = ("Five grouped DebugBench and CodeNet fine-tuning runs complete; no current large-model baseline" if codenet_finetune_ready else "Five grouped DebugBench fine-tuning runs complete; no CodeNet fine-tuning or current large-model baseline")
    checks = [
        ("V1 numeric replay", "complete", "results/revision_v2/audit/initial_replay.csv", "All five classification seeds, retrieval per-query, and repair per-task values"),
        ("Feature-language fixture coverage", "partial_v2_discrepancies", "tests/test_revision_extractor.py;results/revision_v2/extractor/feature_language_manifest.csv;operator_validation.csv;context_validation.csv;construct_validation.csv;validity_validation.csv", "239/241 supported v1 pairs have positive count fixtures; 2 known double-count discrepancies; 45 context zero-count controls pass; multiple/boundary validation incomplete"),
        ("Versioned extractor correction and propagation", "complete_v2_narrow_correction", "src/repairprint/representation_v2.py;tests/test_representation_v2.py;results/revision_v2/extractor/downstream_impact.json;results/revision_v2/repair_corrected/;results/revision_v2/repair_selection_corrected/hybrid_gpu_reconciliation.json", "Full public/CodeNet feature rebuild and affected classification, collision, retrieval and repair recomputation complete; 642-query GPU hybrid replay matched frozen selections and confirmed grades for five changed selections; broader coordinate validation remains"),
        ("Automated real-source extractor audit", "complete_v2_automated_partial_scope", "results/revision_v2/automated_extractor_audit/summary.json;comment_invariance.csv;python_ast_comparison.csv", "400/400 comment invariance; 1080/1120 Python AST coordinate matches on 70 parsable programs; 40 disagreements and no human agreement"),
        ("Invariance and verified mutation sensitivity", "partial_v2", "results/revision_v2/verified_mutations/per_variant.csv", "Twelve executed mutations and 24 preserving edits across four languages; broader mechanisms pending"),
        ("Feature span and exact-count validation", "partial_v2_discrepancies", "tests/test_revision_extractor.py;results/revision_v2/extractor/operator_validation.csv;context_validation.csv;construct_validation.csv;validity_validation.csv", "309 operator, 90 context (positive/negative), 79/81 v1 construct, and 24 validity fixtures pass; v2 fixes both construct failures; deeper boundary coverage pending"),
        ("Controlled mechanism corpus", "partial_v2", "results/revision_v2/verified_mutations/per_variant.csv", "Three constructed mechanisms and tasks repeated across four languages; no diverse independent task corpus or multi-mechanism cases"),
        ("Normalization matched variants", "partial_v2", "results/revision_v2/classification_controls/per_seed.csv;results/revision_v2/matched_raw_ast/per_seed.csv;results/revision_v2/lolo_corrected/per_seed.csv", "Five-seed corrected-vector and raw-AST 45-coordinate matched-selector check plus language exclusion complete; selector ordering and representation semantics still differ"),
        ("Feature-budget sensitivity", "complete_v2_exploratory", "results/revision_v2/feature_budgets/per_seed.csv", "10/20/30/45/60/70 caps on five original splits; chosen after v1 inspection and not an independent optimization"),
        ("External real-defect cohort", "partial_v2", "results/revision_v2/external/bugsinpy_tqdm_source_pairs.csv;results/revision_v2/external/defects4j_lang_source_pairs.csv", "Nine BugsInPy and twelve Defects4J bugs analyzed for paired source sensitivity; historical tests not locally rerun"),
        ("Dataset and LLMBugFix provenance", "partial_v2", "results/revision_v2/provenance/llmbugfix_flow.json;results/revision_v2/external/benchmark_manifest.csv", "LLMBugFix flow and local judge identified; CodeNet judge parity and all dataset licenses not resolved"),
        ("DebugBench classification", "complete_v1", "results/debugbench/", "Five grouped seeds; injected categories only"),
        ("CodeNet classification", "complete_v1", "results/codenet/", "Five grouped seeds; status outcome only"),
        ("Fine-tuned and stronger model baselines", "partial_v2", finetune_evidence, finetune_limit),
        ("Nonlinear downstream learners", "partial_v2", "results/revision_v2/nonlinear_learners/per_seed.csv;results/revision_v2/nested_learners_corrected/debugbench/test.csv;results/revision_v2/nested_learners_corrected/codenet/test.csv", "Five grouped splits per cohort with group-disjoint development choice among four logistic/forest settings; broader family and parameter search pending"),
        ("LOLO source-only", "complete_v2_exploratory", "results/revision_v2/lolo_corrected/per_seed.csv;results/revision_v2/lolo_corrected/predictions.csv", "Five grouped splits with C++, Java and Python exclusion; same benchmark cohort and changing held-out subsets"),
        ("LOMO observed-status", "partial_v1", "results/secondary_codenet/;results/revision_v2/provenance/llmbugfix_flow.json", "Local one-case LLMBugFix judge traced, but CodeNet judge parity unresolved"),
        ("Collision oracle and mechanism witnesses", "partial_v2", "results/revision_v2/collisions/summary.csv;qualitative_case_programs/constructed_collision_witnesses.py", "Empirical oracle and two executable constructed witnesses complete; real-record qualitative interpretation pending"),
        ("Geometry and clustering", "complete_v2_exploratory", "results/revision_v2/clustering_stability/per_seed.csv;results/revision_v2/clustering_stability/assignments.csv", "Five grouped holdouts; k-means and diagonal Gaussian mixture; cluster count fixed to four published categories"),
        ("Cross-language retrieval", "complete_v1", "results/retrieval/", "Two different native relevance definitions"),
        ("Retrieval endpoint and metric expansion", "partial_v2", "results/revision_v2/retrieval_analysis/summary.csv;paired_differences.csv", "MRR/AP/recall and task-group paired intervals complete for two native endpoints; mechanism/action/behavioral relevance pending"),
        ("Multilingual repair", "complete_v2_one_model", "results/revision_v2/repair_multilingual/", "314 Java/C++ tasks and 9420 candidates; one small generator, finite suites, 14 canonical exclusions"),
        ("Matched Python repair", "complete_v1", "results/repair/", "164 tasks; negative vs no-example"),
        ("Prompt-ablation repair", "complete_v2_exploratory", "results/revision_v2/prompt_ablation/", "Seven arms, 164 Python tasks, 5740 graded candidates; no oracle mechanism arm and no Java/C++ replication"),
        ("Second generation model", "complete_v2_exploratory", "results/revision_v2/repair_deepseek/per_task.csv;results/revision_v2/repair_deepseek/paired_differences.csv;results/revision_v2/repair_deepseek/receipt.json", "164 paired Python tasks, 4920 graded candidates; intended pilot ignored query limit and ran full cohort; later jobs reused candidates; finite suites"),
        ("Traceable qualitative corpus", "partial_v2", "qualitative_cases.csv;qualitative_case_analysis.md;qualitative_case_programs/;results/revision_v2/qualitative/codebook_audit.json", "180 cases selected; twelve researcher-coded with codebook/evidence checks; remaining cases and independent annotation pending"),
        ("Computational cost", "partial_v2", "results/revision_v2/cpu_costs/per_repetition.csv;results/revision_v2/cpu_costs_n5000/per_repetition.csv;artifacts/jobs/repair_generation_v2_0.json", "Three repetitions on first 5000 CodeNet rows per language and GPU receipts; full extraction/training/retrieval latency pending"),
        ("Calibration and selective prediction", "partial_v2", "results/revision_v2/selective_diagnosis_corrected/per_seed.csv;receipt.json", "Five grouped fit/development/test splits with validation-chosen thresholds; shift and external calibration pending"),
        ("Learning curves", "complete_v2_exploratory", "results/revision_v2/learning_curve/per_seed.csv;summary.csv", "Seven nested fractions, five holdouts and five subset orders; low fractions have few tasks and incomplete class coverage"),
        ("Bibliography verification", "partial_v2", "results/revision_v2/bibliography/crossref_verification.csv", "33 Crossref title matches, three alternate-source DOI checks, three no-DOI conference items; full metadata/novelty review pending"),
        ("Publication figures and tables", "partial_v2", "paper/figures/revision_repair_by_language.pdf;paper/revision_repair_table.tex", "Repair figure and generated v2 tables complete; required figure suite pending"),
        ("Simulated critical reviews", "interim_partial", "REVIEWER_RESPONSE_SIMULATION.md", "Three internal adversarial passes updated; final passes after extractor correction and completed manuscript pending"),
        ("Manuscript v2", "partial_v2", "paper/main.tex;paper/main.pdf", "21-page compiled draft with formal limit, controls, external cases and multilingual repair; comprehensive restructuring and review pending"),
    ]
    write_csv(ROOT / "EXPERIMENT_COMPLETENESS_MATRIX.csv", [dict(study=a,status=b,evidence=c,limitation=d) for a,b,c,d in checks])
    claims = [
        ("C01", "DebugBench normalized macro-F1 0.343 vs TF-IDF 0.249", "results/debugbench/multiseed_results.csv;predictions.parquet", "five grouped seeds; paired first-seed bootstrap", "Injected category construct; not mechanism", "reproduced_v1"),
        ("C02", "CodeNet normalized macro-F1 0.143 vs TF-IDF 0.241", "results/codenet/multiseed_results.csv;predictions.parquet", "five grouped seeds; paired first-seed bootstrap", "Submission status construct", "reproduced_v1"),
        ("C03", "DebugBench subtype MRR 0.310 vs lexical 0.214", "results/retrieval/per_query.csv", "741 evaluable queries", "Subtype does not establish repair transfer", "reproduced_v1"),
        ("C04", "QuixBugs task-counterpart MRR 0.562 vs lexical 0.859", "results/retrieval/per_query.csv", "80 evaluable queries", "Small independent task population", "reproduced_v1"),
        ("C05", "Normalized repair pass@1 0.409 vs none 0.539", "results/repair/per_task.csv;predictions.parquet", "164 paired Python tasks; bootstrap first experiment", "Finite tests, one model, Python only", "reproduced_v1"),
        ("C06", "Retrospective delta macro-F1 exceeds static", "results/debugbench/multiseed_results.csv", "five seeds; first-seed paired bootstrap", "Post-fix information unavailable at source-only inference", "v1_table_verified"),
        ("C07", "Four-language extractor fixtures pass", "tests/test_representation.py", "three executable tests", "Does not validate all 70 coordinates", "verified_narrow"),
        ("C08", "Mixed-label vector buckets 271 and 2705", "results/revision_v2/collisions/summary.csv", "all eligible rows; exact-vector bucket counts", "Label constructs and exact equality only", "reproduced_v2"),
        ("C09", "CodeNet/LLMBugFix source-count differences", "results/secondary_codenet/human_llm_effect_sizes.csv;results/revision_v2/provenance/llmbugfix_flow.json", "matched problem-language-status strata", "Local one-case judge differs in evidence from CodeNet status; length confounding unresolved", "descriptive_only"),
        ("C18", "LLMBugFix 141216 cleaned to 109930 included", "results/revision_v2/provenance/llmbugfix_flow.json", "streaming lineage and exact ID reconciliation", "2682 omitted for absent local tests; 28384 capped; 220 deduplicated", "reconciled_v2"),
        ("C10", "Source representation coordinates are semantically aligned", "src/repairprint/representation.py", "four simple fixtures", "No comprehensive span or language agreement", "unsupported_broad_claim"),
        ("C11", "Source-only representation is sufficient for mechanism diagnosis", "none", "none", "No independently verified mechanism labels", "unsupported"),
        ("C12", "Java/C++ normalized retrieval below no example", "results/revision_v2/repair_multilingual/per_language_results.csv;per_language_paired_differences.csv", "160 C++ and 154 Java paired tasks, 5000 task bootstraps per language", "One small model, cross-language demonstrations, finite tests", "measured_v2"),
        ("C13", "Calibration supports deployment abstention", "results/secondary_public/selective_diagnosis_results.csv", "test-set exploratory curve", "Thresholds not chosen on separate validation set", "unsupported"),
        ("C14", "Empirical exact-vector oracle accuracy is 0.801 on DebugBench and 0.850 on CodeNet", "results/revision_v2/collisions/summary.csv", "all eligible v1 records; descriptive bucket majority", "Sample-specific, label-informed, not population Bayes accuracy", "measured_v2_exploratory"),
        ("C15", "Java/C++ canonical execution eligibility is 314 of 328", "results/revision_v2/benchmark/validation.jsonl", "full 164-task per-language canonical and buggy validation", "14 canonical compilation failures", "measured_v2"),
        ("C16", "Validity-only and missingness-only DebugBench macro-F1 are 0.284 and 0.269", "results/revision_v2/classification_controls/per_seed.csv", "five original grouped splits", "Exploratory after v1; benchmark construction can confound", "measured_v2_exploratory"),
        ("C17", "Four of ten BugsInPy edited files and one of twelve Defects4J edited files retain an identical vector", "results/revision_v2/external/bugsinpy_tqdm_source_pairs.csv;defects4j_lang_source_pairs.csv", "pinned historical source-pair extraction", "Small project subsets; no local historic-test reproduction", "measured_v2_external"),
        ("C19", "DebugBench feature-budget mean macro-F1 peaks at 0.343 among tested caps at 45 coordinates", "results/revision_v2/feature_budgets/per_seed.csv", "five original grouped splits; training-only selection", "Exploratory sweep after v1; caps 60 and 70 retain 53-56 after filtering", "measured_v2_exploratory"),
        ("C20", "Nested low-data DebugBench macro-F1 is 0.315 vs 0.133 at 1% for RepairPrint and TF-IDF", "results/revision_v2/learning_curve/per_seed.csv;summary.csv", "five grouped holdouts, five nested subset orders per holdout", "At 1%, roughly five training tasks; incomplete class coverage", "measured_v2_exploratory"),
        ("C21", "Eight of twelve executed defect mutations leave the full vector unchanged", "results/revision_v2/verified_mutations/per_variant.csv;summary.json", "three constructed mechanisms across Python, Java, C and C++; same tests for each pair", "Tiny constructed corpus; no population sensitivity estimate", "measured_v2_constructed"),
        ("C22", "Normalized-minus-TF-IDF retrieval MRR is +0.096 on DebugBench and -0.297 on QuixBugs", "results/revision_v2/retrieval_analysis/paired_differences.csv", "117 and 40 task groups respectively; 5000 group bootstrap draws", "Two different native relevance definitions and frozen retrievers", "measured_v2_exploratory"),
        ("C23", "DebugBench random forest mean macro-F1 0.368 versus logistic 0.343 on selected coordinates", "results/revision_v2/nonlinear_learners/per_seed.csv", "same five grouped splits and selected inputs", "Fixed settings, no nested tuning; MLP nonconvergence warnings", "measured_v2_exploratory"),
        ("C24", "Combined extraction median CPU throughput ranges 293-1284 programs/s across four language pilots", "results/revision_v2/cpu_costs/per_repetition.csv;environment.json", "100 ordered CodeNet programs per language, three repetitions, one process", "Small unrepresentative subsets and differing workload from lexical comparator", "measured_v2_pilot"),
        ("C25", "All 309 explicit operator count/span fixtures pass across 103 supported operator-language pairs", "results/revision_v2/extractor/operator_validation.csv", "zero, one and two occurrence cases per pair with exact source spans", "Other coordinate families and boundary/confusable conditions remain incomplete", "verified_v2_partial_extractor"),
        ("C26", "Retrieved pair pass@1 0.409 versus length-matched neutral 0.551 on Python", "results/revision_v2/prompt_ablation/per_task.csv;paired_differences.csv;length_matching.json", "164 paired tasks, five candidates each, 2000 task bootstrap draws; at most one prompt-token difference", "Neutral content contains an instruction; one small model and no oracle relevance", "measured_v2_exploratory"),
        ("C27", "DeepSeek-Coder normalized retrieval pass@1 0.191 versus no-example 0.346 on Python", "results/revision_v2/repair_deepseek/per_task.csv;paired_differences.csv;predictions.parquet", "164 paired tasks, 4920 graded candidates; task-bootstrap delta -0.155, 95% interval [-0.213,-0.090]", "Pilot limit bug caused pilot to run full cohort; full jobs reused those candidates; finite suites and one different model family", "measured_v2_exploratory"),
        ("C28", "All 45 context coordinate-language positive and 45 zero-count fixtures pass", "results/revision_v2/extractor/context_validation.csv", "All twelve context coordinates exercised across supported languages; positive byte spans and parsed zero-count controls checked", "Multiple-occurrence, malformed and boundary conditions remain incomplete", "verified_v2_partial_extractor"),
        ("C29", "Two of 81 non-operator construct fixtures expose double counts", "results/revision_v2/extractor/construct_validation.csv;EXTRACTOR_DISCREPANCY_LOG.md", "79 passing positive v1 fixtures; C++ nullptr and Python yield each count twice instead of once", "Frozen v1 extractor unchanged; corrected v2 impact separately reported", "verified_discrepancy"),
        ("C30", "All 241 supported coordinate-language pairs have a passing positive fixture under v2", "results/revision_v2/extractor/feature_language_manifest_v2.csv;validity_validation_v2.csv", "103 operator pairs, 45 context pairs, 81 construct pairs, 12 parser-validity pairs; 24 validity fixtures pass", "One positive per pair does not establish comprehensive nested, malformed or cross-language semantic validity", "verified_v2_fixture_coverage"),
        ("C31", "Correcting two overlap counts changes public and CodeNet vectors but barely changes grouped classification means", "results/revision_v2/extractor/downstream_impact.json;results/revision_v2/classification_corrected/debugbench/per_seed.csv;results/revision_v2/classification_corrected/codenet/per_seed.csv", "Full feature rebuilds; five grouped seeds replayed against frozen partitions", "Narrow correction only; extractor semantics remain partially validated", "measured_v2_corrected"),
        ("C32", "Corrected retrieval examples leave normalized repair pass@1 unchanged on evaluated cohorts", "results/revision_v2/repair_corrected/python_qwen/receipt.json;results/revision_v2/repair_corrected/multilingual_qwen/receipt.json;results/revision_v2/repair_corrected/python_deepseek/receipt.json", "Affected tasks regenerated and sandbox graded at five candidates per arm; frozen rows reused only where selection unchanged", "GPU hybrid replay reconciled; finite test suites and fixed model/prompt", "measured_v2_corrected"),
        ("C33", "Fixed nonlinear learners increase corrected CodeNet macro-F1 to at most 0.185 among tested settings", "results/revision_v2/nonlinear_learners/codenet_corrected_per_seed.csv", "Five original grouped splits and corrected feature vectors; same selected coordinates", "Fixed settings without nested grouped tuning; below frozen lexical control", "measured_v2_exploratory"),
        ("C34", "Validation-chosen DebugBench abstention lowers accepted error at about half test coverage", "results/revision_v2/selective_diagnosis_corrected/per_seed.csv;receipt.json", "Five group-disjoint fit/development/test splits; thresholds selected on development partitions", "Accepted-subset macro-F1 falls; distribution shift and external calibration untested", "measured_v2_exploratory"),
        ("C35", "GPU-precision hybrid replay matches all 642 frozen selections and verifies grades for five corrected changes", "results/revision_v2/repair_selection_corrected/hybrid_gpu_reconciliation.json;hybrid_gpu_receipt.json", "Original GPU precision; zero frozen replay or changed-grade mismatches", "Applies to three evaluated repair cohorts and this narrow extractor correction", "verified_v2_reconciliation"),
        ("C36", "Automated real-source audit passes 400 comment invariance checks and matches 1080 of 1120 Python AST coordinate counts", "results/revision_v2/automated_extractor_audit/summary.json;python_ast_comparison.csv", "Frozen 400-program sample; independent Python AST on 70 parsable programs", "40 count disagreements; AST semantics differ from extractor registry; no human agreement", "measured_v2_automated_audit"),
        ("C37", "Development-chosen corrected-vector learners score 0.357 DebugBench and 0.181 CodeNet macro-F1", "results/revision_v2/nested_learners_corrected/debugbench/test.csv;results/revision_v2/nested_learners_corrected/codenet/test.csv", "Five group-disjoint fit/development/test splits per cohort", "Narrow four-setting logistic/forest search on existing cohorts", "measured_v2_exploratory"),
        ("C38", "Fixed-budget fine-tuned CodeBERT mean DebugBench macro-F1 is 0.247", "results/revision_v2/finetuned_codebert/summary.csv", "Five original grouped holdouts; group-disjoint development checkpoint choice; replayed prediction-level scores", ("Three epochs and one learning rate; no current large-model fine-tuning" if codenet_finetune_ready else "Three epochs and one learning rate; no CodeNet or current large-model fine-tuning"), "measured_v2_exploratory"),
    ]
    claims.append(("C41", "Corrected-vector clustering mean ARI is 0.107 for k-means and 0.181 for diagonal Gaussian mixture", "results/revision_v2/clustering_stability/per_seed.csv;assignments.csv", "Five grouped holdouts; scores replayed from saved cluster assignments", "Cluster count set from known categories; exploratory existing cohort", "measured_v2_exploratory"))
    claims.append(("C40", "Matched 45-coordinate corrected named observations score 0.343 versus raw AST 0.241 on DebugBench", "results/revision_v2/matched_raw_ast/per_seed.csv;predictions.csv", "Five grouped splits and prediction-level replay; common training-only selector", "Coverage-first selector may favor curated named coordinates; exploratory existing cohort", "measured_v2_exploratory"))
    claims.append(("C42", "Matched 45-coordinate corrected named observations score 0.143 versus raw AST 0.113 on CodeNet", "results/revision_v2/matched_raw_ast/codenet/per_seed.csv;results/revision_v2/matched_raw_ast/codenet/predictions.csv", "Five grouped splits and prediction-level replay", "Coverage-first selector and feature meanings differ; exploratory existing cohort", "measured_v2_exploratory"))
    if codenet_finetune_ready:
        claims.append(("C39", "Fixed-budget fine-tuned CodeBERT CodeNet macro-F1 is reported from five grouped splits", "results/revision_v2/finetuned_codebert_codenet/summary.csv", "Group-disjoint checkpoint choice and replayed prediction-level scores", "Three epochs and one learning rate; no current large-model fine-tuning", "measured_v2_exploratory"))
    write_csv(ROOT / "CLAIM_EVIDENCE_MATRIX.csv", [dict(claim_id=i,claim=c,evidence=e,statistical_support=s,limitations=l,status=t)
                                                   for i,c,e,s,l,t in claims])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    replay = classification("debugbench") + classification("codenet") + retrieval() + repair()
    write_csv(OUT / "initial_replay.csv", replay)
    matrices()
    summary = {"replayed_rows": len(replay), "max_abs_error": max(abs(r["replayed"] - r["published"]) for r in replay),
               "groups": dict(Counter(r["endpoint"] for r in replay))}
    (OUT / "receipt.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
