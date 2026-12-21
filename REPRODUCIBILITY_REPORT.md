# Reproducibility report (revision v2, current status)

The frozen v1 protocol and original manuscript remain in
`configs/experiments/protocol.md`, `artifacts/initial_protocol.sha256`, and
`paper/original_v1/`. All new outputs are under `results/revision_v2/` or
versioned revision files. `requirements.cpu.v2.lock` and
`requirements.gpu.v2.lock` capture the installed CPU and GPU environments.
The extractor v1 double-count discrepancies and provisional v2 correction are
documented in `EXTRACTOR_DISCREPANCY_LOG.md`. The v2 feature rebuilds write to
`data/processed_v2/`, leaving `data/processed/` unchanged. PBS jobs 92589--92599
completed the corpus audit, full public and CodeNet rebuilds, grouped
classification, collision, retrieval, repair-selection, learner, selective
diagnosis, and downstream impact report. Jobs 92601--92619 regenerated and
sandbox-graded only repair arms whose selected examples changed; the merged
cohort receipts are under `results/revision_v2/repair_corrected/`. The later
GPU-precision hybrid audit replayed all 642 queries, matched every frozen
selection, and verified corrected grades for all five changed selections.
Its receipt and reconciliation are under
`results/revision_v2/repair_selection_corrected/`.
The GPU environment is currently located at
`/home/swaminathanj/research_artifacts/NameSem/env`; the CPU environment is
`.venv`. A portable installer and model/data acquisition lock are still needed.

## Verified reproduction commands

From the project root:

```bash
bash scripts/revision_smoke.sh
PYTHONPATH=src .venv/bin/python scripts/revision_collisions.py
PYTHONPATH=src .venv/bin/python scripts/revision_classification_controls.py
PYTHONPATH=src .venv/bin/python scripts/revision_repair_analysis.py
PYTHONPATH=src .venv/bin/python scripts/revision_external_manifest.py
PYTHONPATH=src .venv/bin/python scripts/revision_external_tqdm.py
PYTHONPATH=src .venv/bin/python scripts/revision_external_lang.py
PYTHONPATH=src .venv/bin/python scripts/revision_llmbugfix_provenance.py
PYTHONPATH=src .venv/bin/python scripts/revision_verified_mutations.py
PYTHONPATH=src .venv/bin/python scripts/revision_feature_budgets.py
PYTHONPATH=src .venv/bin/python scripts/revision_learning_curve.py
.venv/bin/python scripts/revision_learning_analysis.py
.venv/bin/python scripts/revision_retrieval_analysis.py
PYTHONPATH=src .venv/bin/python scripts/revision_nonlinear_learners.py
PYTHONPATH=src .venv/bin/python scripts/revision_cpu_costs.py
.venv/bin/python scripts/revision_prompt_analysis.py
.venv/bin/python scripts/revision_prompt_table.py
PYTHONPATH=src .venv/bin/python scripts/revision_repair_corrected_aggregate.py
.venv/bin/python scripts/revision_hybrid_gpu_reconcile.py
.venv/bin/python scripts/revision_extractor_impact_report.py
```

GPU generation used PBS jobs 92523.hn01 and 92524.hn01 with one A100 each,
followed by CPU scoring job 92525.hn01. These jobs exited successfully. The
scripts are `run_on_astra/revision_repair_full.pbs` and
`run_on_astra/revision_repair_full_score.pbs`. Generation is resumable by
candidate shard and scoring caches grades by candidate-file SHA-256. The
full run has 314 eligible Java/C++ tasks and 9,420 candidate-level results in
`results/revision_v2/repair_multilingual/`.

The original 32 reported classification, retrieval, and Python repair values
were replayed from prediction-, query-, or task-level artifacts with maximum
absolute discrepancy 1.11e-16. The generated collision, control, and
multilingual repair tables read their machine-readable v2 result files.

## Outstanding reproducibility gaps

- Source-file and local-test acquisition for BugsInPy and Defects4J requires
  upstream repositories and historic dependency environments. The paired
  source check is reproducible; historic test execution is pending.
- The exact original LLMBugFix status script and test file were pinned by
  SHA-256, but their one-case judge is not equivalent to CodeNet's official
  judging protocol by evidence currently available.
- The project has no single installation script that reconstructs both
  environments and all pinned model revisions on a fresh host.
- Comprehensive per-coordinate extractor validation and stronger generation
  models remain incomplete. The seven-arm Python prompt study has complete
  generation, grading, task-level results, and length diagnostics. A separate
  DeepSeek-Coder-6.7B-Instruct jobs 92560--92565 exited successfully. The
  intended pilot ignored its query limit and covered all 164 tasks; later full
  jobs reused its candidate files, producing identical graded outputs. The
  4,920-candidate result is one full experiment. The generation source and
  configuration are tied to the saved revision hash; changing either will
  invalidate the candidate cache.
