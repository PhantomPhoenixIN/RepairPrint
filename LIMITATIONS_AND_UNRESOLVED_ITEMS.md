# Limitations and unresolved items

1. **Extractor validity:** 241 supported coordinate-language combinations are
   inventoried. Current added tests cover comments, strings, unsupported NA,
   45 context positives plus 45 zero-count controls, 79 passing v1 construct positives, and 24
   parser-validity fixtures. The corrected v2 extractor has a passing positive
   fixture for all 241 supported pairs, while negative, nested,
   malformed and boundary expectations remain incomplete. C++ `nullptr` and Python `yield`
   double counts have been corrected in a separate v2 extractor. Full public and
   CodeNet corpus and dependent classification, collision, retrieval and repair
   impact checks are complete. A GPU-precision hybrid-selection replay checked
   all 642 queries, with no frozen-cache mismatches; all five changed examples
   have matching corrected grades.
   The fully automated replacement checked 400 real programs for comment invariance (400 pass) and compared 1,120 Python coordinate counts against the independent standard-library AST (1,080 match). A post-hoc AST definition reconciliation accounts for all 40 disagreements: 25 annotation-only index counts, 11 explicit `elif` branches, and four chained-assignment counts. This reconciliation uses the same sample and is not independent validation. A separate preselected v3.1 Python holdout matched 6,848/6,848 AST coordinate comparisons on 428 parsable programs; this remains a Python count check and does not establish cross-language span or boundary validity. No human agreement is claimed.
2. **Representation and task meaning:** the empirical bucket oracle is
   label-informed and sample-specific. It is not population Bayes error or a
   macro-F1 ceiling. DebugBench categories are injections, CodeNet statuses
   are judge outcomes, and neither is independently adjudicated mechanism.
   The four-language verified mutation corpus has only three constructed
   tasks/mechanisms per language and cannot estimate prevalence or sensitivity
   over developer defects.
3. **LLMBugFix:** local outcome provenance and filtering are resolved, but its
   one-case judge has not been aligned with CodeNet's official judge. Origin
   comparisons remain descriptive.
4. **External datasets:** BugsInPy `tqdm` and Defects4J `Lang` source-pair
   analyses are small and project-specific. Selected historical triggers
   reproduced the buggy failure and fixed pass for all nine `tqdm` bugs and
   twelve `Lang` bugs. `Lang` bug 5 required a build-only Maven parent
   substitution from unavailable 28-SNAPSHOT to cached release 28; full
   historical suites were not run. No universal defect-class transfer is claimed.
5. **Repair:** all three languages show retrieval below no-example generation
   under one 1.5B model and one cross-language example design. The new 14
   ineligible Java/C++ canonical tasks are listed in the validation artifact.
   A seven-arm Python prompt-content study controls added length to within
   one token but uses a meaningful neutral instruction, so it does not isolate
   an inert context budget. A second, larger model family on Python also shows
   retrieval harm, but its no-example score is lower; the intended pilot
   inadvertently covered the full cohort. Oracle-relevance and broader
   model/language outcomes remain absent. A passing finite suite is not full
   functional correctness. The corrected normalized-selection results leave
   reported pass@1 unchanged; the full GPU hybrid-selection audit is complete.
6. **Qualitative evidence:** 180 cases are selected, but only a small number
   have been interpreted and coded; the taxonomy is provisional. No human
   agreement or adjudication is claimed.
7. **Statistics and costs:** v1 uncertainty often conditions on a single fitted
   model. New Java/C++ intervals resample paired tasks, but model-fitting
   variation is not included. The revised nested learning curve and retrieval
   intervals also share finite held-out populations. Extraction/training/inference cost comparisons
   and full multiplicity-controlled confirmatory analyses remain pending.
8. **Fine-tuned baseline:** CodeBERT was fine-tuned for three epochs at one learning rate across five grouped DebugBench holdouts, choosing checkpoints on group-disjoint development data. The DebugBench and CodeNet means are 0.247 and 0.270; the search is narrow and there is no current large-model fine-tuning comparison.
9. **Manuscript:** the draft compiles, includes the appendix at the bottom,
   and preserves unfavorable results. It is not yet structured or detailed to
   the level of the 22-page EviCode reference. The main paper is about 12 pages
   before references and appendix. Citation and claim audits remain partial.
