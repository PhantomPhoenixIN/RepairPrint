# RepairPrint qualitative sampling protocol v2

Declared 2026-12-08 before examining individual case source for interpretation.
This is an exploratory analysis of cohorts whose aggregate v1 results were already
known. Sampling uses seed 20261208. The intended corpus is 180 cases,
with a reserve list for unavailable source or candidate output.

## Sampling frame and strata

1. DebugBench grouped first-seed predictions: 18 RepairPrint-correct/lexical-wrong,
   18 lexical-correct/RepairPrint-wrong, 12 both-wrong, and 12 both-correct.
   Stratify each cell by native injection category and language.
2. CodeNet grouped first-seed predictions: use the same four-cell allocation.
   Stratify
   by execution status and language. These are outcomes, not mechanisms.
3. Full-vector mixed-label collisions: select 20 buckets across both datasets
   with at least two different labels; preferentially sample within-task
   contrasting pairs and preserve the actual record identifiers.
4. Retrieval: select 10 DebugBench and 10 QuixBugs queries, split between
   normalized-better and lexical-better reciprocal ranks. The relevance
   definitions remain separate.
5. Repair: select 20 paired Python tasks, split among no-example-only success,
   retrieval-only success, both success, and both failure when available.
   Candidate-level contrasts require the original generated candidates and
   test outcomes; a task-level pass@1 contrast alone is not a paired-candidate
   success claim.

The target is 180 cases across five source frames. One program may appear in
more than one frame; preserve frame-specific case IDs and report overlaps.
Do not imply population prevalence from these purposive strata.

## Case analysis

For each case, record ID, dataset version, source path or stored record, native
label, language, task, representation version, feature values and spans when
recomputed, model outputs, retrieval rank if applicable, candidate source and
execution log if applicable, correction provenance, verified witness, and all
interpretive codes with uncertainty. Unknown mechanism is an allowed value.
Two distinct passes are required: (i) extract and freeze case identifiers,
(ii) interpret source and candidate behavior. Case examples chosen for the
paper must be marked as randomly drawn or purposively selected after analysis.

No independent human annotators are available in the current environment.
The case analysis is researcher interpretation and must not be presented as
human adjudication or inter-annotator agreement.
