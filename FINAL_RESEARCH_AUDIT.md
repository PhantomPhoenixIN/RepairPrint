# RepairPrint research audit — revision in progress

Updated: 2026-12-16. **Acceptance status: incomplete.** This file records verified
work and remaining scientific gates; it does not certify a publication-ready
paper. The frozen v1 protocol and manuscript snapshot are intact, and all four
frozen protocol hashes still verify.

## Evidence completed in this revision

- The v3.1 extractor manifest records 241 supported pairs with positive and
  zero-count fixtures, 229 repeated-unit checks, and 233 span checks. Its
  126 additional multiple-occurrence fixtures pass. Nested, malformed, and
  confusable combinations remain outside this coverage.
- Rebuilt v3.1 features and completed five-seed grouped classification for
  DebugBench (4,156 eligible rows) and CodeNet (141,599 eligible rows), plus
  corrected collision summaries. The GPU hybrid replay covered 642 queries
  across three cohorts with zero changed hybrid examples and zero v2 replay
  mismatches; its receipt is under `results/revision_v3/repair_selection_corrected/`.
- Reproduced all nine selected BugsInPy `tqdm` historical triggers and all
  twelve selected Defects4J `Lang` JUnit triggers. Eleven Lang bugs built with
  their historical parent POM. Lang-5 required a documented build-only Maven
  parent substitution; its original and override runs are separate artifacts.

- Replayed 32 reported v1 values from lower-level prediction, query, and task
  artifacts; maximum arithmetic difference was 1.11e-16.
- Resolved the original Java/C++ sandbox process-limit failure inside
  networkless Bubblewrap. Of 328 canonical Java/C++ tasks, 314 have a passing
  canonical and failing or timed-out buggy program; 14 canonical compile
  failures remain with exact IDs.
- Generated and securely graded 9,420 candidates on those 314 tasks using the
  original six arms and Qwen2.5-Coder-1.5B-Instruct. Normalized retrieval is
  below no-example generation in both C++ and Java under task-paired bootstrap
  intervals. This extends, but does not explain, the frozen Python finding.
- Completed a seven-arm Python prompt-content study on all 164 original tasks
  (5,740 graded candidates). A neutral prompt within one token of each
  retrieved-pair prompt scores pass@1 0.551 versus 0.409 for the pair, with no
  target truncation; this limits prompt-length-only explanations.
- Completed a different-family DeepSeek-Coder-6.7B-Instruct Python comparison
  on all 164 original tasks (4,920 graded candidates). Normalized retrieval
  scores pass@1 0.191 versus 0.346 without an example; the paired difference
  is -0.155 (95% task-bootstrap interval -0.213 to -0.090). The intended pilot
  processed the full cohort because its query limit was ignored; the later
  full jobs reused exactly those outputs. These are one experiment, not two.
- Computed exact-vector bucket counts, conditional entropy, empirical oracle
  accuracy/error, and selected-45 sensitivity for DebugBench and CodeNet.
  Two constructed behavioral witnesses execute in isolation.
- Ran five-seed DebugBench validity, missingness, length/surface, language,
  selected/full, shared-coordinate, operator, and 45-dimensional raw-AST
  controls. The selected-45 run exactly reproduces the frozen result.
- Completed a five-split feature-budget sweep; a nested seven-fraction learning
  curve with five subset orders per holdout; and a fixed-configuration
  five-learner DebugBench comparison. These are exploratory on the v1 cohort.
- Executed twelve constructed defect mutations and 24 preserving edits across
  Python, Java, C, and C++ under isolated tests. Eight mutations leave the full
  vector identical; this small corpus is diagnostic rather than representative.
- Recomputed retrieval AP/recall and task-group paired MRR intervals on the
  two frozen native relevance endpoints. DebugBench's high subtype relevance
  density explains why random ranking is a strong control there.
- Pinned current BugsInPy and Defects4J metadata (501 and 854 bug records),
  then extracted nine `tqdm` and twelve `Lang` historical buggy/fixed source
  pairs. Four of ten Python edited files and one of twelve Java edited files
  preserve the full vector. Historical triggers were subsequently reproduced
  for all nine `tqdm` bugs and all twelve `Lang` bugs. The `Lang` bug 5 build
  required substituting the cached released commons-parent 28 POM for the
  unavailable 28-SNAPSHOT parent in both revisions; its paired JUnit trigger
  failed on the buggy revision and passed on the fixed revision. This is a
  documented build-environment adaptation, not an unmodified historical build.
- Reconciled LLMBugFix counts and local outcome provenance to its status
  script, one-case test file, cap, and deduplication. CodeNet judge parity is
  still unestablished.
- Added 45 independently specified positive count fixtures and 45 parsed
  zero-count controls for all twelve context coordinates across supported
  languages; all pass. Including 24
  parser-validity checks, 239 of 241 frozen v1 supported pairs have passing
  positive fixtures; 79 of 81 construct fixtures pass. Negative checks for other coordinate families, multiple-occurrence,
  malformed, and boundary checks remain incomplete.
- Found two overlap defects in the frozen extractor: one C++ `nullptr`
  produces `literal_null=2`, and one Python `yield` produces `yield=2`.
  The frozen instrument remains unchanged; a separately versioned correction
  removes the overlapping counts.
- The separate v2 extractor passes all 81 construct fixtures and 24
  parser-validity checks, bringing supported-pair positive fixture coverage
  to 241/241. Full public (4,744 rows) and CodeNet (251,529 rows) feature
  rebuilds completed. Corrected five-seed grouped macro-F1 changed by
  -0.000099 on DebugBench and +0.000068 on CodeNet; mixed-label bucket counts
  did not change. DebugBench normalized retrieval MRR changed from 0.309726
  to 0.309670, and QuixBugs was unchanged at six decimals.
- Regenerated and sandbox-graded 70 affected repair candidates across three
  model/cohort comparisons and the seven-arm prompt ablation. Normalized
  repair pass@1 did not change in any of the three cohorts. Python hybrid
  pass@1 fell by 0.00610 under Qwen and 0.00122 under DeepSeek; the prompt
  ablation pass@1 values did not change. A GPU-precision replay checked all
  642 hybrid queries against the frozen cache: no replay mismatches occurred.
  Five corrected selections changed, and each has matching regenerated grades.
- Fine-tuned cached CodeBERT on the five original grouped DebugBench holdouts with a group-disjoint development split for checkpoint choice. Prediction-level replay gives mean macro-F1 0.247 (standard deviation 0.040), below the frozen CodeBERT probe at 0.327 under this fixed three-epoch configuration. The matching five-seed CodeNet fine-tuning run gives mean macro-F1 0.270 (standard deviation 0.018), above frozen CodeBERT at 0.197 and token TF-IDF at 0.241 under this fixed configuration. No current large-model baseline is claimed.
- Added a dimension-matched raw-AST control on the same five grouped DebugBench splits: corrected named observations score mean macro-F1 0.343 versus 0.241 for 45 selected raw AST counts. The common coverage-first selector may favor the curated named vocabulary.
- Completed the corresponding five grouped CodeNet splits in job 92824: corrected named observations score mean macro-F1 0.143 versus 0.113 for 45 selected raw AST counts. The shared selector and dimension do not isolate a language-normalization effect.
- Extended corrected-vector clustering to five grouped holdouts with saved assignments: mean adjusted Rand index is 0.107 for k-means and 0.181 for diagonal Gaussian mixture. The number of clusters uses the known category count.
- Completed five-seed corrected-vector DebugBench language exclusion for C++, Java and Python, with prediction-level replay of 30 model/split scores. Mean normalized macro-F1 is 0.334, 0.339 and 0.315, versus 0.264, 0.240 and 0.181 for token TF-IDF. These are held-out subsets of the existing cohort.
- Ran fixed-configuration nonlinear learners on five CodeNet grouped splits
  and validation-chosen selective diagnosis on five DebugBench grouped
  fit/development/test splits. These do not establish nested hyperparameter
  tuning or performance under distribution shift.
- Froze a 180-case qualitative sample, exported 20 real collision pairs and
  20 repair cases with candidate sources, and analyzed twelve cases. A
  codebook audit now verifies every assigned code has an inclusion rule and
  every interpreted case has evidence and a mechanism status. A 400-program
  independent human extractor annotation package is prepared. A fully automated
  replacement now checks 400 real programs for comment invariance (400 pass) and
  1,120 Python coordinate counts against the standard-library AST (1,080 match;
  40 disagreements). An explicit keyword-based, post-hoc definition reconciliation accounts for all 40; it is not independent validation. No human annotation or agreement is claimed.
- Compiled a 23-page revised PDF, including references and appendix at the
  bottom, with generated v2 tables and vector figures. The main text remains
  materially shorter and less complete than the requested journal treatment.

## Acceptance gates still open

`EXPERIMENT_COMPLETENESS_MATRIX.csv` records each study's status.
The highest-priority gaps are comprehensive validation of all 241 supported
feature-language combinations; broader independent invariance and mutation
corpora; fully matched normalization controls; stronger and
  fine-tuned model baselines; prompt-content replication and broader
  generator/language repair experiments; broader external defect validation with
full historical suites and broader projects; completion of the 180-case qualitative coding;
statistical/efficiency figures; and full manuscript restructuring and review.
The 400-program human annotation study was replaced, at the author’s request, by the automated real-source audit. The replacement has narrower validity scope and leaves broader independent extractor validation to perform. The 40 observed count disagreements have post-hoc definition explanations.

The bibliography has 39 entries. Thirty-three DOI/title pairs matched
Crossref, three DOI entries were checked against alternate publication pages,
and three conference entries have no DOI in the BibTeX. Full reference and
novelty verification is not complete. The claim-evidence matrix covers primary
claims but has not yet inventoried every sentence-level claim.
