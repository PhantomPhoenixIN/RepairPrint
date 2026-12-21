# RepairPrint revision plan (v2, 2026-12-08)

## Scientific target

Measure what an explicit source-only representation observes, where it loses
defect-relevant information, whether its comparisons transfer across languages,
and whether retrieval based on it changes executed repair. Preserve the v1
protocol and results; write v2 results under `results/revision_v2/`.

## Ordered work and evidence gates

1. **Audit and freeze.** Preserve the original manuscript; verify every reported
   aggregate from per-instance artifacts; inventory missing and failed runs;
   inspect source, dataset manifests, runtime, and label provenance. This gate
   must pass before treating any old output as a baseline.
2. **Extractor validity.** Build a manifest of all 70 coordinate/language support
   combinations, adversarial fixtures with count and span expectations, and
   metamorphic checks. Record disagreements. Any extractor correction creates a
   new version and invalidates affected cached vectors and downstream results.
3. **Observability and information loss.** Run executable, provenance-recorded
   transformations; compute exact and mixed-label collisions, empirical bucket
   accuracy ceilings, conditional entropy, and selected case witnesses. Separate
   exact discrete collisions from continuous-vector neighborhoods.
4. **Dataset and inference controls.** Audit label provenance, exclusions, task
   components, and near duplicates. Compare normalization, missingness,
   dimensionality, validity, length, language, lexical and AST controls under
   unchanged grouped test partitions. New selection and tuning use grouped
   training/development partitions only.
5. **External and transfer evidence.** Vet candidate datasets against license,
   provenance, execution and label compatibility. Run feasible coverage and
   sensitivity experiments without inventing a universal label. Qualify
   LLMBugFix outcomes until judge parity is demonstrated.
6. **Retrieval and repair.** Diagnose the Java/C++ sandbox within isolation;
   validate canonical and buggy programs before generation. Pilot costs before
   scheduling a staged, matched prompt/model experiment. Preserve no-retrieval,
   random, lexical, and negative findings.
7. **Qualitative analysis.** Freeze a stratified sample before reading cases;
   keep IDs, code digests, outcomes and selection probabilities; distinguish
   real records from constructed counterexamples. Prepare but do not impersonate
   independent human annotation.
8. **Synthesis.** Generate tables/figures from verified machine-readable data;
   revise claims and manuscript; conduct three documented critical reviews;
   compile, page-check, and audit all numerical statements.

## Resource rules

- Use PBS CPU/GPU reservations, per-stage logs, configuration hashes, atomic
  receipts, resumable shards, and no more than two RepairPrint GPUs at once.
- Keep all original v1 data/results read-only. The manuscript snapshot is in
  `paper/original_v1/` with a SHA-256 manifest.
- A primary v2 comparison is declared before its results are inspected.
  Analyses motivated by v1 results are exploratory on the existing cohorts.
- Missing human reviewers, incompatible external licenses, or unsafe execution
  are recorded as blockers; no simulated evidence substitutes for them.

## Completion gate

The revision is complete only when `EXPERIMENT_COMPLETENESS_MATRIX.csv` has
evidence-backed outcomes for every required study, the manuscript and artifact
tables are synchronized, and remaining independent-human or external-resource
requirements are explicitly disclosed. A runnable job or plan is not a result.
