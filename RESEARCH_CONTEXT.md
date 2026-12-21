# RepairPrint continuation record

## 2026-12-21 — Project orientation and master journal-revision request

User asked to understand the existing project, then supplied `/home/swaminathanj/codex` as the CPU/GPU configuration source. Read `SYSTEM_CONFIGURATION.md` and `CONVERSATION_LOG.md`. Keep all research work here. GPU work uses PBS and the existing shared two-worker pool; long CPU jobs use saved progress and prequeued successors. Preserve running allocations. Installation commands are for the Jupyter terminal after official compatibility checks.

User supplied a master research execution brief covering audit, positioning, resource management, reproducibility, 18 experiment families, prospective protocols, dataset provenance, leakage, authoritative extractor, comprehensive independent validation, genuine human review where available, semantic invariance/sensitivity, strong controlled baselines and five-seed characterization. No fabricated evidence; negative results must remain. Existing inspected populations are exploratory. Roles requested do not authorize inventing independent reviewers or annotations.

User explicitly authorized storing required project files for this and future work at `https://github.com/PhantomPhoenixIN/RepairPrint.git`, including normal repository commits/pushes. Remote initially contained only README at commit `699065c13593d07992b18ba72660abb698c12847`. Local project had no Git history. Initialized research branch `research/journal-audit-20261221`, fetched remote and retained its ancestry without replacing existing project files.

Before modifications, backed up 627 code/manuscript/annotation/metadata files to `artifacts/master_revision_backups/20261221T045535Z/source_manuscript_and_metadata.tar.gz`, with per-file manifest; archive 7,588,701 bytes. Large experimental outputs stay untouched in their original locations.

Read main manuscript, included scientific theory/qualitative/tables, original and revised protocols, audit and limitations, decision log, core extractors and representative scripts. Identified mixed v1/v2/v3.1 claims, stale Lang-6 trigger statement, C++ 0.242 versus 0.243 rounding inconsistency, cross-project GPU imports/environment and nonportable GPU lock. Legacy smoke calls functions that rewrite existing matrices/results, so do not use it as a preservation-safe audit.

Compute inspection: current interactive PBS 93136 is Jupyter named RepaiPrint, one CPU/4 GB; affinity shows 56 CPUs but this is not its allocation. No local `nvidia-smi`. PBS showed all six GPUs occupied. TrajCode shared workers 93134/93054 run with successors 93135/93058 and controller 93133; reuse existing inbox if GPU work becomes ready, do not duplicate/cancel them. Reference registry is under TrajCode/full_corpus_run/artifacts/gpu_scheduler_registry.json (read only so far).

Created read-only audit program `scripts/master_research_audit.py` with project logging, stage markers, output checksums, lock, frozen hash checks, existing-test execution, v1 arithmetic replay and v2/v3 corrected-feature/prediction replay. Legacy main()/matrices() are never invoked. Detached audit submitted as **93145.hn01**, `run_on_astra/RepairPrint_master_audit.pbs`, one CPU/8 GB/96 hours, prequeued afterany recovery canceled on completion or application error. Outputs: `results/master_20261221/01_audit/`; logs: `logs/master_20261221/`.

Created initial audit/known-issue/execution-plan documentation, 18 logical module directories, legacy inventory, registry and TeX-block claim catalog using `scripts/master_audit_catalog.py`. The initial claim catalog is not a finished atomic sentence-level evidence audit; candidate artifact links must be adjudicated. Do not claim all experiments have been semantically inspected or rerun.

## Next actions

Verify job 93145 and its successor in qstat, inspect logs and validated markers; fix audit failures without modifying legacy outputs. Run catalog script once, reconcile status files to actual completed stages, verify frozen artifacts remain unchanged. Resolve documented manuscript inconsistencies in a versioned manuscript. Finish independent extractor specifications and prospective protocols before new outcomes. Publish redistributable code/documentation/manifests on the authorized research branch, excluding datasets/weights/environments/caches and material with unresolved redistribution rights. Record commit, push and exact remaining work here.
