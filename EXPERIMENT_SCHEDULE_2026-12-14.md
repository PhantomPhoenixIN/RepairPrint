# RepairPrint experiment schedule, 2026-12-14

| PBS job | Study | Inputs and output | State at submission |
|---|---|---|---|
| 92797.hn01 | Grouped development selection, DebugBench | Corrected v2 vectors; `results/revision_v2/nested_learners_corrected/debugbench/` | Completed; five test scores recorded; manuscript updated |
| 92798.hn01 | Grouped development selection, CodeNet | Corrected v2 vectors; `results/revision_v2/nested_learners_corrected/codenet/` | Completed; output recorded |
| 92800.hn01 | Larger CPU extraction/lexical cost comparison | First 5,000 CodeNet programs per language, three repetitions; `results/revision_v2/cpu_costs_n5000/` | Completed; output recorded |
| 92804.hn01 | Automated extractor audit | Frozen 400-source sample; `results/revision_v2/automated_extractor_audit/` | Completed; 400/400 comment invariance and 1080/1120 Python AST matches |

The first DebugBench submission, 92795.hn01, completed using frozen vectors before the corrected input was installed. Its files are retained under `results/revision_v2/nested_learners/debugbench/` and are not used as the corrected result. Job 92796.hn01 was canceled before a CodeNet result was produced.

The author chose a fully automated alternative to independent human annotation. Job 92804.hn01 completed the frozen 400-program comment-invariance and independent Python AST checks; results are under `results/revision_v2/automated_extractor_audit/`. Historical BugsInPy/Defects4J test reproduction and additional GPU model baselines still require environment and experiment setup; no result is claimed for them here.

## GPU continuation

| PBS job | Study | Dependency and output |
|---|---|---|
| 92808.hn01 | Fine-tuned CodeBERT DebugBench classification, seed 42 pilot | Completed; one reserved GPU; `results/revision_v2/finetuned_codebert/seed_42/` |
| 92809.hn01 | Same experiment, remaining four grouped seeds | Completed after `92808.hn01`; one reserved GPU; `results/revision_v2/finetuned_codebert/seed_{123,2026,3407,7777}/` |
| 92810.hn01 | Fine-tuned CodeBERT CodeNet status classification, seed 42 pilot | Completed; one reserved GPU; `results/revision_v2/finetuned_codebert_codenet/seed_42/` |
| 92811.hn01 | Same CodeNet experiment, remaining four grouped seeds | Completed after `92810.hn01`; one reserved GPU; `results/revision_v2/finetuned_codebert_codenet/seed_{123,2026,3407,7777}/` |
| 92813.hn01 | Verify CodeNet predictions and update manuscript | Completed after `92811.hn01`; writes `summary.csv`, the TeX result table, matrices, and `paper/main.pdf` |

Each seed uses a group-disjoint development split for checkpoint selection and the unchanged grouped test split. The five-seed prediction replay yields mean macro-F1 0.247 and is reported in the paper.


## CPU continuation

| PBS job | Study | Outcome |
|---|---|---|
| 92818.hn01 | Corrected-vector DebugBench language exclusion | Completed; five grouped splits, 30 model/split scores; `results/revision_v2/lolo_corrected/` |
| 92819.hn01 | Matched 45-coordinate raw AST control | Completed; five grouped splits; `results/revision_v2/matched_raw_ast/` |
| 92820.hn01 and 92821.hn01 | Corrected-vector clustering stability | Completed; second job added saved cluster assignments for metric replay; `results/revision_v2/clustering_stability/` |
| 92824.hn01 | Matched 45-coordinate raw AST control on CodeNet | Completed; five grouped splits and predictions saved in `results/revision_v2/matched_raw_ast/codenet/` |
