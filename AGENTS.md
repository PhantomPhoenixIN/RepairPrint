# RepairPrint execution and continuation

The user's objective is the complete research agenda and journal revision, not a single stage. Continue independent ready work when a stage finishes; do not stop simply because one job or cache completes.

## GPU retention — explicit user correction

The user explicitly corrected the release of GPU job 93165 after embedding extraction. Retain the **RepairPrint-owned persistent GPU worker** until verified whole-project completion or the user's explicit stop. Completion/failure of an individual task, CPU dependencies, package installation, or an empty task inbox must NOT release its allocation or cancel its renewal.

- Current pool registry: `artifacts/gpu_pool/registry.json`; use qstat to verify current ownership/state, rather than assuming these historical IDs remain current.
- Tasks go to `artifacts/gpu_pool/pending/` with argv lists, declared input markers and validated completion markers. Ready tasks must not be blocked behind unready tasks.
- `content/files/RepairPrint_gpu_worker.py` and its matching PBS file reserve a 96-hour worker with a prequeued afterany successor. Preserve acquired allocations when updating code; deploy noncritical changes through the next successor or existing task inbox.
- Historical stage-specific GPU PBS scripts are retained as provenance. Do not use them to replace the persistent worker for new stages.
- Do not cancel, rename, or take over unrelated project workers. The user's latest instruction explicitly requires retaining RepairPrint's acquired allocation; another project's shared pool is not a reason to release it.
- Do not write `artifacts/project.complete.json` from a stage-level completion. All scientific acceptance gates must be evaluated before whole-project completion is claimed.

## Evidence and environment

Keep frozen v1/v2/v3 code/results unchanged. Candidate v4, later studies, failed attempts, runtime corrections and exploratory analyses require explicit version provenance. Planning rows, dataset acquisition and cache completion are not efficacy results. Never fabricate human reviews or agreement.

Current CPU environment is `.venv`. GPU worker uses the existing working NameSem runtime read-only; `env-gpu` is a project-local overlay prepared for additional pure-Python dependencies. Follow `/home/swaminathanj/codex/SYSTEM_CONFIGURATION.md`: library installation commands are provided for the Jupyter terminal. Missing dependencies must not stop independent studies or release a healthy GPU.

Generated/benchmark programs execute only inside the fail-closed networkless sandbox. New runtime v2 binds existing Java configuration files read-only on nodes whose JDK uses `/etc` symlinks; it does not expose host `/etc`, weaken policy or enable networking.

Update RESEARCH_CONTEXT.md, experiment status and the authorized GitHub research branch with concrete results, failures, current PBS IDs and exact next steps. Keep datasets, weights, environments and source/candidate caches out of Git; publish derived results/manifests with licensing provenance.
