# Analysis protocol — journal revision, version 1

Frozen timestamp and SHA-256 are in the adjacent `.freeze.json`. This protocol is written **after** the historical v1/v2/v3 benchmark findings and the initial 2026-12-21 audit/Java study were observed. It does not preregister them retrospectively. The first Java protocol and the numeric-correction holdout have their own earlier freezes. Current v4 propagation on existing labels is exploratory.

## Questions and endpoints

1. **Observability:** independent coordinate counts and spans, exact checked-vector agreement, unsupported/parse-failure coverage. Primary validation unit is a sampled program; dependencies within tasks/projects must be retained. Report malformed sources separately.
2. **Discarded information:** exact buckets, mixed-native-label fractions, conditional entropy and finite-sample bucket-majority accuracy. The oracle is label-informed and sample-specific, not population Bayes accuracy or a macro-F1 ceiling. Executed witnesses establish specific losses, not prevalence.
3. **Characterization:** grouped native-target macro-F1 is primary; weighted F1, balanced accuracy, accuracy, macro precision/recall, MCC, class support/confusions and calibration are secondary. DebugBench injection categories and CodeNet execution outcomes remain separate targets.
4. **Transfer:** native-target task/language/origin/project tests, with eligibility and label equivalence established independently. No causal origin effect follows from the one-case LLMBugFix judge.
5. **Retrieval:** MRR primary; AP and recall@1/5/10 secondary. Keep native subtype versus task-counterpart relevance separate; report galleries, relevance densities and zero-relevant queries.
6. **Repair utility:** paired task-average pass@1 primary; pass@5, first-candidate success and failure categories secondary. No-example is mandatory. Tests are finite behavioral evidence, not proof of full correctness.
7. **Why demonstrations harm/help:** compare no example, retrieved pair, random, token-matched neutral, source-only/fixed-only/diff/observations forms, and a separately justified oracle-relevance arm. The neutral instruction is meaningful content and cannot be called inert. Oracle access must be labeled explicitly and cannot be presented as source-only deployment.
8. **Additional evidence:** source/specification/historical correction/behavioral witness/execution feedback are distinct input settings, without an assumed monotonic hierarchy. Additional features create a separately named extension; preserve the original 70 coordinates.

## Existing populations and leakage

Reuse historical primary eligibility and five outer task-component splits for version-effect comparisons. All preprocessing, feature selection, dimensionality reduction and development choices fit on training/development data only. Outer seeds are 42, 123, 2026, 3407 and 7777. Stochastic initialization repetitions, when feasible, are 11, 29 and 47 inside each fixed outer split; keep their variance separate from split variation.

Every variant and historical trajectory stays in its task/project component except explicitly designed counterpart retrieval. Audit buggy/fixed/pair/normalized aliases and descriptions; add scalable CodeNet candidate generation followed by exact five-token-shingle Jaccard verification. Predeclare sensitivity thresholds 0.80, 0.90 and 0.95. Record candidate-generation recall limits and any resource truncation; do not claim exhaustive near-duplicate absence from approximate candidates. Inspect large connected components and report changed populations before fitting new comparisons.

## Model selection and controlled comparisons

Fixed-learner representation comparisons retain the frozen logistic probe as a baseline. Fair tuning comparisons use the same outer splits, a group-disjoint 20% development portion of training components, and no more than 24 development trials per learner/representation comparison. Record the resolved grid before execution; unused trials are not redistributed after test inspection. Include logistic regression, linear SVM, random forest, histogram boosting and compact MLP where appropriate. Check convergence and report failures.

Dimension budgets are 10/20/30/45/60/70 and a separately reported reasonable full-capacity setting. Select/reduce inside training only. Training-component budget fractions are 0.01/0.05/0.10/0.25/0.50/0.75/1.00 with nested component orders; preserve incomplete class coverage. Equal dimensions do not imply equal information capacity. Compute-matched comparisons require actual pilot measurements before freezing final budgets.

The additional embedding candidate is `nomic-ai/CodeRankEmbed`, pinned to `3c4b60807d71f79b43f3c4363786d9493691f8b1` after reviewing its official model card/API. Selection is based on its published code-embedding role, before any RepairPrint test score. The card declares MIT and a custom-code architecture; dependency/source review and safe offline loading are required before execution. No superiority or compatibility outcome is assumed. A modern decoder representation comparison may reuse the pinned Qwen source model, with pooling/context settings frozen before evaluation. Model-card training cutoff is unverified; no contamination-free claim is made.

## Statistics

Use paired problem/task-component bootstrap resampling with 10,000 draws and RNG seed 3407 for newly declared contrasts. Keep all candidates of one repair task together. Do not resample generated candidates as independent tasks. For repeatedly held-out records, summarize contributions by task before resampling; do not count five holdouts as five independent datasets. Report per-split and per-initialization values. Training-conditional bootstrap uncertainty is labeled as such.

Declare comparison families before executing them. Apply Holm correction only to explicitly declared confirmatory families and report raw/adjusted p-values and effect sizes together; exploratory families remain visibly exploratory. No independent external confirmatory family is activated yet. A zero-width empirical bootstrap interval in an all-success sample is not proof of population perfection. Program-level Wilson intervals require independence assumptions and are not a substitute for task/project-aware inference.

## External validation and stopping

ManyBugs and Bugs.jar top-level metadata are acquired, not their source/scenario outcomes. Before any external confirmatory use, freeze an addendum naming exact project/bug revisions, held-out population, exclusions, licenses, target relevance, all model/prompt choices, budgets, and primary family. Do not use the external test population for feature corrections, prompt design or threshold choice. Post-test changes are exploratory and need a different reservation. If an untouched population cannot be established, report that limitation instead of declaring confirmation.

Exclusions must be mechanical and logged: missing required provenance/source/tests, incompatible license, unbuildable historical dependency, canonical failure, source parse eligibility where the endpoint requires it, or failed isolation. Do not remove valid difficult records because they harm scores. All selected records/seeds/budgets are processed or assigned a documented failure/exclusion. No outcome-dependent early stopping. Preserve the original failed pilot and ensure query limits are actually enforced before any new full generation.

Use the shared two-slot GPU pool, one GPU per independent task, allocated-device locks, resumable checkpoints and atomic validated markers. Do not cancel unrelated processes or release busy workers. Pilot/full resource budgets must be frozen from measured pilots before each costly full study; queue states are not allocated GPU time. Missing human annotators remain an external requirement, never synthetic agreement.

## Acceptance

All scientific families, atomic claims, references, costs, licenses and clean-host reproduction must be reconciled before submission readiness. Compiling a PDF, completing an audit job or improving one metric does not close these gates.
