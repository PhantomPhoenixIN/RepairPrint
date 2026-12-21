# Manuscript change log

The original manuscript and bibliography were copied intact to
`paper/original_v1/` with a SHA-256 manifest before revisions.

| Date | Change | Evidence |
|---|---|---|
| 2026-12-08 | Added formal source/semantics/evidence distinctions, exact-vector equivalence, deterministic indistinguishability, and empirical oracle formula | `paper/revision_theory.tex`; collision table generated from `results/revision_v2/collisions/summary.csv` |
| 2026-12-08 | Added exploratory DebugBench validity/missingness and dimensionality controls | Five-seed `results/revision_v2/classification_controls/per_seed.csv` |
| 2026-12-08 | Corrected the former blanket statement that Java/C++ canonical execution failed | 314/328 eligible tasks under corrected Bubblewrap limit; exact exclusions retained |
| 2026-12-08 | Added Java/C++ executed repair results and paired uncertainty while preserving Python negative finding | 9,420 candidate outcomes and per-language result CSVs; generated table and vector figure |
| 2026-12-08 | Added real same-vector cases, external historical-fix examples, and sampled repair help/harm contrasts | Archived IDs, source hashes, candidate files, and qualitative case analysis |
| 2026-12-08 | Reconciled LLMBugFix lineage and qualified judge comparability | `results/revision_v2/provenance/llmbugfix_flow.json` |
| 2026-12-08 | Replaced obsolete Python-only and unresolved-provenance statements; added nested learning curve and feature-budget sensitivity | `results/revision_v2/learning_curve/summary.csv`; `results/revision_v2/feature_budgets/per_seed.csv`; revised manuscript PDF |
| 2026-12-08 | Added four-language executed invariance and defect-sensitivity check with explicit constructed-case provenance | `results/revision_v2/verified_mutations/per_variant.csv` and twelve source pairs |
| 2026-12-08 | Added four sampled classification disagreement analyses and task-group retrieval intervals | Archived source pairs and probabilities; `results/revision_v2/retrieval_analysis/paired_differences.csv` |
| 2026-12-08 | Added fixed-configuration nonlinear learner comparison and a bounded CPU extraction pilot | `results/revision_v2/nonlinear_learners/per_seed.csv`; `results/revision_v2/cpu_costs/per_repetition.csv` |
| 2026-12-08 | Added explicit count, multiple-occurrence, negative, and span fixtures for 103 supported operator-language pairs | `results/revision_v2/extractor/operator_validation.csv`; feature manifest updated; no extractor changes |
| 2026-12-08 | Added seven-arm Python prompt-content study, length-matched control, paired interval, and generated table | `results/revision_v2/prompt_ablation/`; 5,740 candidate outcomes |
| 2026-12-09 | Added second-family Python repair result and disclosed the ignored pilot limit | `results/revision_v2/repair_deepseek/`; 4,920 candidate outcomes; generated table and paired interval |
| 2026-12-09 | Added positive count and span checks for every supported context coordinate-language pair | `results/revision_v2/extractor/context_validation.csv`; 45 passing fixtures |
| 2026-12-09 | Corrected stale appendix statement that all Java/C++ canonical programs failed, and generated a cross-model repair coverage table | `scripts/build_appendix.py`; `paper/appendix_content.tex` |
| 2026-12-09 | Expanded positive extractor fixtures to 239 of 241 frozen v1 pairs and 241 of 241 corrected v2 pairs; logged two double counts without changing frozen v1 | `results/revision_v2/extractor/feature_language_manifest_v2.csv`; `EXTRACTOR_DISCREPANCY_LOG.md` |
| 2026-12-09 | Matched the qualitative codebook to all 13 codes assigned in 12 interpreted cases, with evidence/status checks | `results/revision_v2/qualitative/codebook_audit.json` |
| 2026-12-09 | Added the versioned overlap correction, full-corpus impact and targeted sandbox-graded repair sensitivity while retaining frozen v1 estimates | `results/revision_v2/extractor/downstream_impact.json`; `results/revision_v2/repair_corrected/` |
| 2026-12-14 | Reconciled all 642 GPU-precision hybrid selections and updated extractor-impact claims | `results/revision_v2/repair_selection_corrected/hybrid_gpu_reconciliation.json`; five changed selections, zero frozen replay or grading mismatches |
| 2026-12-14 | Added 45 parsed zero-count controls for all supported context coordinate-language pairs | `results/revision_v2/extractor/context_validation.csv`; 90 of 90 positive/negative fixtures pass |
| 2026-12-14 | Added five-seed GPU fine-tuned CodeBERT result, retaining its unfavorable comparison with frozen CodeBERT and the normalized vector | `results/revision_v2/finetuned_codebert/summary.csv`; group-disjoint checkpoint selection and prediction-level score replay |
| 2026-12-14 | Added five-seed CodeNet fine-tuned CodeBERT result and per-seed table | `results/revision_v2/finetuned_codebert_codenet/summary.csv`; prediction replay and automatic manuscript build in PBS job 92813 |
| 2026-12-14 | Replaced first-seed DebugBench language-exclusion text with five-seed corrected-vector results and table | `results/revision_v2/lolo_corrected/per_seed.csv`; 30 scores replayed from 8,000 prediction rows |
| 2026-12-14 | Added matched 45-coordinate raw-AST and five-split clustering stability results | `results/revision_v2/matched_raw_ast/`; `results/revision_v2/clustering_stability/`; scores replayed from predictions and assignments |
| 2026-12-14 | Added retrieval AP/recall, full and selected collision diagnostics, CodeNet--LLMBugFix observed-status transfer, and DebugBench language-exclusion outcomes to the manuscript | `results/revision_v2/retrieval_analysis/summary.csv`; `results/revision_v2/collisions/summary.csv`; `results/secondary_codenet/observed_status_transfer.csv`; `results/debugbench/multiseed_results.csv` |

The EviCode reference in `paper/` is 22 pages and gives detailed sections for
formulation, design, five research questions, discussion, implications,
threats, and reproducibility. The current RepairPrint PDF is 22 pages total,
including three pages of references and four appendix pages. The main text
needs more substantive work before it matches that level of detail. The
appendix is included at the end of `paper/main.tex`, as requested.

| 2026-12-15 | Incorporated completed five-split CodeNet matched 45-coordinate raw-AST control; replayed all ten scores from saved predictions | `results/revision_v2/matched_raw_ast/codenet/`; mean macro-F1 0.143 versus 0.113 |

| 2026-12-15 | Resolved the three residual Python AST branch discrepancies using lexical `elif` tokens; all 40 cross-parser count differences now have post-hoc definition explanations | `results/revision_v2/automated_extractor_audit/disagreement_analysis.json`; not independent validation |
