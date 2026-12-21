# RepairPrint revision protocol v2 (prospective freeze)

Date: 2026-12-08. This file supplements, and does not edit, the frozen v1
protocol (`configs/experiments/protocol.md`). The v1 result pattern was already
observed when this protocol was written. Any v2 analysis of the same rows is
therefore exploratory unless an untouched external cohort and its evaluation
plan are frozen before access to labels.

## Questions and endpoint families

1. Extraction validity: exact count and source-span agreement by supported
   coordinate/language pair; false positives on strings/comments; NA behavior.
2. Invariance and sensitivity: paired exact-vector equality and normalized
   distance for verified-preserving edits; paired detection and distance for
   executed failing mutations. Report language, mechanism, length strata.
3. Information retention: empirical bucket accuracy ceiling and conditional
   entropy for discrete representations, within-task and cross-task mixed-label
   collisions, and qualitative witnesses. Do not interpret this as population
   Bayes error or a macro-F1 ceiling.
4. Predictive comparisons: grouped macro-F1 primary; balanced accuracy,
   per-class F1, MCC, Brier, log loss, and cost secondary. Keep v1 partitions;
   use an inner grouped validation partition for all new tuning.
5. Retrieval: MRR, AP, recall at 1/5/10, relevance density, zero-relevant
   queries, and paired task-group intervals for each native relevance target.
6. Repair: task-averaged pass@1/pass@5, first-candidate success, paired
   task-group intervals, and failure statuses. The no-example arm is mandatory.

## Experimental controls and analysis rules

- Record original and revised representation versions separately. Never
  replace v1 results in place.
- Matched representation variants retain identical cohort, split, learner,
  feature budget and development procedure where scientifically comparable.
- Compare budgets 10, 20, 30, 45, 60 and 70 after training-only selection;
  raw-AST dimension matching uses training-only selection.
- The new collision oracle is A*=N^-1 sum_b max_y n(b,y), and its empirical
  error is 1-A*. Use original categorical labels and report bucket counts.
- For controlled mutations, require a passing original and failing mutant
  under the same independent tests. Do not call a transformation semantic
  preserving without a precondition plus execution or proof.
- For repair, pilot prompt length and runtime first. Fixed candidate count,
  seed policy, test suite and sandbox apply to all compared arms. New arms are
  exploratory on HumanEvalFix because its v1 outcomes are known.
- Resample task components or problems, never individual candidates, for
  uncertainty. Report all five split values. Use Holm adjustment only for
  explicitly declared families of simultaneous confirmatory comparisons.
- Preserve all failures and exclusions with a reason and population count.

## Status

Protocol declared before new v2 result inspection. The initial v1 audit and
all subsequent decisions are recorded in `RESEARCH_DECISION_LOG.md`.

## Python prompt-content ablation, declared before execution

This stage reuses all 164 eligible Python HumanEvalFix tasks, the pinned
Qwen2.5-Coder-1.5B-Instruct revision, five candidates per task/arm, the
original sampling seed policy, the same cross-language normalized-retrieved
archive item, and the same isolated tests. The seven arms are: no example,
neutral text length-matched to the retrieved pair, retrieved buggy source only,
retrieved corrected source only, retrieved unified diff only, retrieved source
observations only, and the original buggy-corrected pair. Record actual input
token count, demonstration token count, query-context truncation and output
budget hits. The primary exploratory comparison is pair versus no example;
pair versus neutral length is the prompt-budget diagnostic. Other comparisons
are exploratory. This design does not include an oracle same-mechanism item
or a second generator and must not be interpreted as a full causal account of
retrieval degradation.

## Different-family generator replication, declared before execution

Use the locally cached, pinned `deepseek-ai/deepseek-coder-6.7b-instruct`
revision `e5d64addd26a6a1db0f9b863abf6ee3141936807` as a larger,
different-family generator. Its published model card and paper identify the
instruction-tuned code-model family; this is a model-capacity/family check,
not a predeclared expectation that it will outperform the Qwen generator on
RepairPrint tasks. Keep the 164 originally eligible Python tasks, same six
retrieval/no-example arms, five candidates, seed policy, output cap, target
tests, and isolated scorer. Tokenization and chat templates are native to the
model, so actual token counts must be reported; generation randomness is not
paired at the same token stream across models. Run an eight-task pilot (four
per shard) and grade it before full generation. Preserve the failed pilot if
the model or scorer cannot support the protocol; do not silently change the
task population. The staged PBS jobs are 92552--92557, dependent on completion
of the prompt-content study.
