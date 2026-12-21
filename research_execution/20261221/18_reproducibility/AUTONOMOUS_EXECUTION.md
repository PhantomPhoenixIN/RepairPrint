# Autonomous execution and scope

The prepared pipeline runs through PBS without an open Codex session. Job IDs below are historical launch IDs; use qstat and the registries for current successors.

- Persistent GPU: artifacts/gpu_pool/registry.json, pending/done/failed inboxes. Original acquired worker 93178, successor 93179. Completion or failure of an experiment never writes the project-complete or stop marker.
- Research supervisor: artifacts/research_supervisor/registry.json; current 93245 (R), successor 93276 (H), following initial 93241. It renews near hour 94, submits prepared CPU jobs after validated prerequisites, caps new RepairPrint CPU-queue requests at 16 CPUs, prevents duplicate submissions, and records source hashes.
- Statistics controller: artifacts/statistics_reconciler/, current 93244 (R), successor 93275 (H), following initial 93243. It refreshes paired task-component analyses as completed fit sets arrive; decoder-v1 scores are excluded.
- Secure prompt grading: 93189 -> 93195. Retrieval-v2 preparation/grading are submitted by the supervisor after valid embeddings. All benchmark/generated programs execute inside the networkless sandbox.
- Publication: the research supervisor checks every 30 minutes, replays available prediction metrics, builds the live model table, compiles the draft twice, exports bounded derived evidence, and pushes the authorized research branch. Source changes are explicitly committed during development. Raw datasets, model weights and source/candidate caches remain local.

## Prepared dependencies and scheduled actions

1. Prompt-content generation: 478 tasks, 7 arms, 5 candidates; generation completed, grading continues independently.
2. Numerical decoder pilot: reproduced float16/eager non-finite hidden states; bfloat16/SDPA passed finite/unit-vector checks and float32 agreement. Its gated v2 full cache is running on the same acquired GPU.
3. Corrected decoder probes: original DebugBench all/parsable/no-syntax/single/logic-reference subsets; duplicate thresholds 0.80/0.90/0.95; CodeNet original and 0.90 groups. One refit job runs at a time; existing non-decoder fits remain preserved.
4. Additional CodeNet failure-only and accepted-versus-failed runs, plus 0.80/0.95 sensitivity: admitted under CPU limits after corrected cache availability.
5. Retrieval/action study: count, token, character, decoder, specification, random and privileged correction-delta selection. All arms share strengthened alias exclusions. Nine securely graded pilot queries gate the full study. None/count candidate reuse requires exact rendered-prompt and generation-parameter agreement.
6. CodeRankEmbed: 512-token pilot/full cache and 8192-token pilot/full cache, then five-seed four-C logistic probes on each native cohort. These GPU tasks already exist in the persistent inbox and wait for the documented einops installation. At most one CodeRank CPU probe runs concurrently.
7. Paired statistics: token/character, corrected decoder and CodeRank comparisons use exact paired test identities and cluster resampling. Separate v3 intervals control five reference comparisons within each setting/partition; no global cross-setting significance claim.
8. Available endpoint arithmetic, automatic table/draft compilation and GitHub checkpoints repeat as evidence arrives.

Controlled semantic witnesses (1,032 variants), witness-budget projections, language-conditioned source/contract conflicts, Python span checks and LSH audits have completed their narrow scopes; their outputs are preserved and exported.

## External requirements and unimplemented agenda

This is an autonomous **prepared-pipeline scheduler**, not a claim that every master-prompt experiment has been implemented. The full journal agenda is not complete. The existing registry/plan still contains open families: authoritative extractor contracts and comprehensive coordinate/recovery/span fixtures, independent C/C++ parser validation, genuine human review, the full learner/dimension/data/compute-budget and robustness matrix, remaining transfer/efficiency/qualitative studies, real developer-project checkout and execution, atomic adjudication of the legacy manuscript, reference review and independent clean-host reproduction. An untouched external evaluation protocol must be activated before external outcome analysis. Dataset harness acquisition alone does not close real-world validation.

No automatic script declares whole-project completion, fabricates these outcomes or releases the last RepairPrint allocation while these gates remain open. PBS's 96-hour allocation limit still applies; afterany successors resume caches, but a held successor is not an allocated GPU and availability across a renewal cannot be guaranteed. The project-specific two-hour acquire-before-release adapter is implemented in RepairPrint_handoff.py and runs inside the renewing research supervisor. Twelve queue/health/idle safety tests and four malformed-state resilience tests pass (16 total). It requires a running replacement, fresh CUDA challenge, a live blocked old-worker task and distinct physical devices before retiring the old job; it preserves busy workers and defers at the global three-allocation ceiling. Current acquired workers are not restarted to load enhancements; replacement workers load the per-job challenge support. No live replacement/retirement is claimed merely from these tests. Existing unrelated pool handoff controllers are not ownership transfer.

## Manual dependencies

The central system configuration requires package additions through the Jupyter terminal. Commands are in JUPYTER_DEPENDENCIES.md: project-overlay einops==0.8.1 for CodeRank; CPU libclang==18.1.1 for the future independent C/C++ oracle. Neither missing dependency stops other prepared work or releases the GPU. No human agreement statistic is generated automatically.

## Failure handling

Checkpoint/configuration mismatches and invalid numerical/behavioral outputs stop only the affected study and are retained for diagnosis. GPU OOM reduces batch size without discarding records. Wall-time/signal interruptions leave afterany recovery chains. General application/data-definition errors are not retried blindly or called successful. Failed-task receipts and public autonomous status files identify work requiring a future correction; uninterrupted Codex monitoring is not required to retain completed work or continue the prepared graph.

Initial detached publication job93274 is queued; it is not an allocated CPU job until qstat reportsR. Future workers also isolate malformed descriptors, child-launch errors and invalid completion markers as task failures while retaining the GPU. The current acquired parent is not restarted to load these guards.
