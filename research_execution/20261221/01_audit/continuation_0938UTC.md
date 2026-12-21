# Continuation checkpoint — 2026-12-21

The complete journal agenda remains in progress. No stage receipt is a whole-project completion gate. The user explicitly corrected the earlier release of GPU 93165 after representation extraction; project AGENTS.md records the persistent-retention requirement.

## Allocation and active work

- Persistent GPU worker 93178.hn01 on gpu03, successor 93179.hn01, retains its device across tasks, failures and dependency waits. Its current task is seven-arm multilingual repair generation. No GPU was canceled during this continuation.
- CPU controlled CodeNet comparison 93181 (successor 93183), duplicate-augmented CodeNet threshold 0.90 comparison 93206 (successor 93209), secure prompt pipeline 93189 (successor 93195). Check qstat and registry for current states.
- Additional public threshold 0.80 / 0.95 jobs 93211 / 93212; single-defect and logic-focused subset jobs 93213 / 93216. Require completion markers before reporting results.
- Exact controlled-split membership export 93220; task-enriched LSH recall follow-up 93222. The original 200-random-source diagnostic had no positive pairs; its null recall remains preserved. Follow-up selects native task/language groups independently of observed edges and cannot establish exhaustive global recall.

## Completed narrow studies

- Five-seed DebugBench, parsable-only and syntax-excluded comparisons each completed 55 fits. Each nonconstant representation receives four C trials inside grouped development partitions. Native injection categories are prediction targets, not independently verified mechanisms. Caches are candidate v4.
- LSH audit: 256,273 records; 34,722 exactly verified five-token-shingle edges at 0.80. Components at 0.80 / 0.90 / 0.95: 3,430 / 3,849 / 3,920; largest: 74,202 / 39,895 / 37,947. Candidate recall is approximate. Short sources without five-token shingles are excluded from this matching; original exact components remain connected.
- Repair preparation: 478 eligible tasks (164 Python, 154 Java, 160 C++). Nine-task pilot generated and graded 315 candidates. Full generation remains active; pilot scores are not full-study results.
- CodeRankEmbed snapshot 3c4b60807d71f79b43f3c4363786d9493691f8b1 acquired and checksummed. It is not a completed representation comparison. GPU overlay imports existing torch/transformers, but einops is absent. Exact Jupyter commands are in the dependency document. No package was installed by the assistant.
- Export/preservation completed: 1,751 derived files exported; all 627 original snapshot files still match their hashes.

## Failures and corrections retained

- Preparation 93186 consumed a generator twice; materialize the source task list.
- Preparation 93190 exposed cn02 Java configuration failure, diagnosed by 93192: JDK symlinks point outside original sandbox mounts. Versioned sandbox_runtime_v2 binds only existing Java policy files read-only and hashes them, preserving isolation and network restrictions. It does not change cryptographic policy. Invalid initial runtime outcomes are retained separately from benchmark defects.
- Group sensitivity 93199 failed before fitting because its configuration hash was extended after writing. Failed directory preserved; corrected 93202 completed 55 public threshold-0.90 fits.
- Acquisition 93204 succeeded; queued verification skips completed download. It is not an independent model experiment.

## Remaining acceptance gates

Authoritative extractor semantics and full independent coordinate/span validation; matched learner/dimension/data/computational comparisons; transfer; mechanism-oracle retrieval; external developer-defect execution; behavioral witnesses/information loss; complete statistics and qualitative analysis; atomic claim/reference adjudication; manuscript restructuring; clean-host reproduction. Human annotation is external and must never be fabricated. Previously inspected populations remain exploratory, without retrospective preregistration.
