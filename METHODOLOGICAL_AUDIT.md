# Initial methodological audit (2026-12-08)

## Preserved evidence

- The frozen v1 SHA-256 values match the current config, ontology, and
  extractor. A separate snapshot preserves the pre-revision manuscript.
- V1 receipts report 4,156 eligible DebugBench rows, 141,599 CodeNet rows,
  741 evaluable DebugBench retrieval queries, 80 evaluable QuixBugs queries,
  and 164 eligible Python repair tasks with 4,920 candidate grades.
- Four frozen encoder families were evaluated at 256 and 512 tokens. Secondary
  CodeNet transfer analysis completed in PBS job 92501.hn01, exit status 0.

## Critical scientific weaknesses

1. **Construct validity:** three executable fixture tests exercise a small
   subset of the 70-coordinate registry. Some grammar mappings may be wrong;
   span and count validation is incomplete.
2. **Label meaning:** DebugBench categories are injected labels. CodeNet fields
   are execution outcomes. LLMBugFix status labels were assigned by a local
   one-input/output-pair judge; parity with CodeNet's judge is unknown. None is
   independent human mechanism adjudication.
3. **External validity:** the primary labeled datasets are controlled tasks or
   contest submissions. No real developer-defect cohort is analyzed.
4. **Confounding:** parse validity, language, length, benchmark construction,
   and task composition may explain part of the DebugBench advantage and
   human/LLM source-count differences.
5. **Representation limits:** 271 DebugBench and 2,705 CodeNet buckets have
   mixed labels, but bucket size, membership, empirical oracle accuracy,
   conditional entropy and behavioral witnesses are not yet reported.
6. **Uncertainty:** v1 bootstrap intervals are conditional on one fitted
   holdout. Five seed values are available, but model-fitting variation and
   retrieval intervals are not fully characterized.
7. **Repair:** Java and C++ canonical checks fail in the sandbox; the 164-task
   repair conclusion is Python-only. The negative normalized-vs-none result
   needs prompt, token-budget and example-content controls.
8. **Qualitative evidence:** the manuscript has no prospectively sampled,
   traceable real-case analysis or independent annotations.
9. **Reproducibility:** exact environment manifests exist, but no complete
   locked installation, smoke pipeline, config-hashed v2 receipts, or generated
   final tables/figures yet exists.

## Code-level observations to investigate

- `representation.py` shares node type aliases across four Tree-sitter
  grammars; collisions among aliases and field names require explicit tests.
- `experiments.py` selects coordinates on training rows, as required, but
  normalization variants, learner effects, and per-class support are absent.
- `retrieval()` uses different relevance definitions for DebugBench and
  QuixBugs; these scores are not directly comparable as one task.
- The repair harness's Java JVM initialization and C++ compiler process
  creation fail under the current namespace/process configuration. Reproduced
  failures were not evidence that canonical source is incorrect.

## Audit status

The initial replay recovered 20 grouped classification macro-F1 rows, six
retrieval MRR rows, and six task-averaged repair pass@1 rows from lower-level
artifacts. The maximum absolute difference from published CSV values was
1.11e-16. This establishes arithmetic agreement only.

The original 512-process sandbox limit collided with approximately 506 active
threads under the host account. Raising the limit to 1024 within the existing
networkless Bubblewrap user namespace allowed isolated Java and C++ compilation
and execution. A separate v2 canonical validation found 154/164 Java and
160/164 C++ tasks eligible. Of the 14 canonical compile failures, Java cases
include Java 11 incompatibilities and source syntax errors; C++ includes absent
Boost/OpenSSL headers and one malformed source/harness combination. Exact IDs
are in `results/revision_v2/benchmark/validation.jsonl`. These cases remain
ineligible pending environment or source-provenance resolution.

The v2 empirical collision analysis found 271 mixed-label full-vector buckets
on DebugBench and 2,705 on CodeNet, matching v1 bucket counts. The corresponding
program fractions are 0.632 and 0.246. The empirical best deterministic bucket
accuracies are 0.801 and 0.850. These are sample-specific exact-vector limits,
not estimates of population Bayes error or macro-F1.

The LLMBugFix lineage is now explicit. `merged_cleaned.jsonl` contains 141,216
rows; `merged_with_status.jsonl` contains 138,534. The status script skips
records lacking a local test, and runs one input/output pair with language-
specific 2--4 second limits. RepairPrint retains the first five records in
each problem-language-generator-status stratum (110,150 rows), then removes
220 exact within-dataset duplicates, leaving 109,930. All status-bearing
rows pass the other RepairPrint support/size/generator filters. Source script,
test-file paths and SHA-256 values are recorded in
`results/revision_v2/provenance/llmbugfix_flow.json`. This resolves the count
discrepancy and local label provenance; judge comparability remains open.

The full revised repair run produced 9,420 securely graded candidates for
160 C++ and 154 Java tasks. Normalized retrieval is below no-example generation
in both languages under task-paired bootstrap intervals. This does not identify
whether demonstration content, extra prompt length, model capacity, or other
factors cause the degradation. Prompt ablations remain required.

Pinned external source-pair checks cover nine BugsInPy `tqdm` bugs (ten edited
files) and twelve Defects4J `Lang` bugs (twelve edited files). Four and one
edited files, respectively, retain identical full RepairPrint vectors.
Neither project's historical test suite has yet been executed in this revision.
