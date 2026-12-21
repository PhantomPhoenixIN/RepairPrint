# Analysis protocol v1

H1 through H10 are research hypotheses. This initial freeze covers a published
injection-category study and an observed-outcome study. H1, H3, H6, H8 and H9
require additional independent evidence for their full claims. Dataset labels
stay native, and results on published injection categories describe those categories.

| RQ | Evidence and target | Endpoint | Control |
|---|---|---|---|
| 1 | Authored source fixtures and expected syntax observations | Per-fixture property recovery | Correct and unusual source |
| 2 | Buggy source and published injected categories | Macro-F1 | Priors, length, AST and lexical |
| 3 | Same rows, native category, same linear model and grouped partitions | Paired macro-F1 difference | Static, specification text, and observed source-count changes |
| 4 | CodeNet and authentic LLMBugFix samples | Descriptive within-stratum differences | Task, language and reported outcome; judge mismatch limits interpretation |
| 5 | Held-out QuixBugs language pairs and DebugBench native subtypes | MRR | Token TF-IDF and random ranking |
| 6 | DebugBench native labels and CodeNet symptoms | Macro-F1 | Grouped language and task holdout |
| 7 | Test-executed repairs only | Empirical success-at-1 | Matched retrieval/generation/test budget |
| 8 | Source-only named vector and native labels | Mixed-label collision counts and coverage | Trimmed and full representation |

Use five seeded group holdouts with 20% of task components reserved for test per
split. Use a further grouped 20% of the remaining components for validation
where calibration or tuning is performed. Primary linear probes use fixed
regularization. Fit vocabulary, imputation and scaling on training only. Start with
the complete registry and remove constant and overly correlated probes using
training features alone. Rank remaining probes by observed training coverage,
then preset registry order, and retain at most 45. Record every retained probe.
The cap is a predeclared interpretability budget. Compare with the uncapped pool.
For retrospective increments use the same feature subset picked on buggy code.
Use 2,000 paired task-component bootstrap draws on the first seed for the
predefined normalized versus lexical and retrospective versus static contrasts.
Use identical eligible rows for information comparisons. Report uncertainty
conditional on the fitted models and sampled holdout. Additional comparisons
are exploratory. Never interpret a corpus label as a confirmed human root cause.

For QuixBugs, restrict relevance to cross-language counterparts on held-out
tasks. No label-dependent tuning against that gallery. DebugBench archives
come from training tasks only, require different languages and are scored
against native subtype equality. Keep zero-relevant-query counts explicit.
