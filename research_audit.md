# Research audit — journal execution revision

Started 2026-12-21. **Acceptance: incomplete.** Fresh verification results belong under `results/master_20261221/01_audit/`; a successfully generated catalog does not establish scientific validity.

## Preservation and scope

The pre-change source, manuscript, annotation package and metadata are archived at `artifacts/master_revision_backups/20261221T045535Z/`: 627 files in a verified 7,588,701-byte archive, with per-file SHA-256 manifest. Existing datasets, models, candidates, caches and results remain in place. No Git history existed locally. The supplied GitHub remote initially contained only its README, commit `699065c13593d07992b18ba72660abb698c12847`; the research branch retains that ancestor.

The full current main manuscript and its included scientific sections/tables were read. Historical plans, decisions, audits, protocols, extractor implementations, tests and representative execution scripts were inspected. A static catalog will enumerate remaining scripts, receipts, datasets, logs and large artifacts. Static enumeration is explicitly distinct from a full semantic review or fresh execution of every experiment.

## Evidence already present

The project reports five grouped classification seeds, cross-language retrieval, executed Python/Java/C++ repair, prompt-content controls, a second Python generator, collision diagnostics, selected historical trigger reproduction, nonlinear learner controls, fine-tuned CodeBERT and partial independent extractor checks. `existing_experiment_inventory.csv` retains the original reported completion states and limitations; these states are not automatically promoted to fresh verification.

Three extractor generations coexist: frozen v1; v2 overlapping-node corrections for C++ `nullptr` and Python `yield`; v3.1 additionally handling Python f-string interpolation and assignment expressions. v3.1 is the **candidate**, pending comprehensive independent validation. Original 70-coordinate definitions stay identifiable. No extension is silently substituted.

## Priority findings

1. The manuscript combines frozen and corrected endpoints. Each claim and table needs an explicit extractor/model/cohort provenance.
2. The qualitative Lang-6 passage says its historical trigger was not rerun, while later v3 artifacts and main text report reproduction. Verify IDs/build adaptations before updating it.
3. C++ normalized repair is printed as 0.242 in an included table and 0.243 in prose. Resolve using per-task outcomes and one declared rounding convention.
4. The GPU lock contains nonportable `file://` dependencies, and launchers import DeltaCode utilities/use NameSem's environment. A self-contained reproduction is not established.
5. The legacy `revision_smoke.sh` invokes writers that replace historical matrices/results. The new audit invokes only read-only replay functions and writes separate outputs.
6. Broader C/C++/Java independent validation, CodeNet near-duplicate linking, matched tuning budgets, stronger embeddings, oracle-relevance repair, broad developer-defect validation and qualitative coding remain open.
7. Real human annotation/agreement is an external requirement if pursued. Prepared packages and automated checks cannot substitute for independent annotators.

## Current compute evidence

The visible Jupyter PBS allocation requests **one CPU and 4 GB**, despite a 56-core affinity mask and large host RAM. The inherited local `PBS_JOBID` is stale, so it is not evidence of a current resource entitlement. Local checks were kept single-threaded; sustained work uses explicit PBS requests. Local `nvidia-smi` is unavailable. PBS reported all six GPUs allocated; shared TrajCode jobs 93134 and 93054 were running, with held successors 93135 and 93058. These are observations subject to change, not new RepairPrint allocations. Reuse the existing pool for ready GPU tasks; preserve its workers and controller.

The first detached read-only CPU audit is job **93145.hn01**. Its independently recorded outcome, existing-test replay, frozen hashes, feature-cache hashes and prediction-level replays will determine what can be marked verified.

## Claim-audit limitation

`manuscript_claim_audit.csv` indexes exact paragraphs/table rows across recursive TeX inputs. Artifact suggestions are explicitly keyword candidates. Atomic claim separation, correct evidence attachment, source verification and statistical adjudication remain pending. No sentence-level audit is claimed complete.

## Verified execution update

Job 93145 completed successfully: 33,490 files inventoried, 31,109 content-hashed, 104 original source files statically parsed, 75 receipts inventoried, zero inventory errors. All four frozen hashes and existing tests passed. Thirty-two frozen endpoints replay with maximum absolute error 1.11e-16. Four v2/v3 feature caches and forty corrected classification values verified against saved predictions. Large-file inventory entries explicitly retain pending content verification except the separately verified feature caches.

The independent javac study (93149, after failed infrastructure attempt 93147) evaluated 482 of 500 selected sources, with 6,838/7,230 coordinate matches and 184/482 exact checked vectors. It exposed a concrete Java primitive-float keyword/count collision. New v4 candidate regression tests pass; a separately frozen numeric-only holdout (93158) matches 492/492 eligible programs, with eight parse exclusions. Branch/assignment/try definition discrepancies remain unresolved. No full-registry or span-validity claim follows.

V4 cache rebuild 93151 completed: public cache byte-identical to v3.1; 193 buggy and 23 delta vectors changed across 251,529 CodeNet/LLMBugFix records. Primary CodeNet propagation 93153 completed ten fits on five original grouped splits. Selected mean macro-F1 is 0.143291 versus v3.1 0.143339 (17 changed predictions); full mean is 0.145723 versus 0.145839 (131 changed predictions). Full-vector mixed-label buckets are 2,708 versus v3.1 2,706; selected buckets are 2,960 versus 2,959. Secondary learner/transfer propagation remains open.

Independent raw digest/component audit 93156 found zero source/fixed/pair digest mismatches and passed all ten primary split checks. Components remain 791 public and 3,181 CodeNet/LLMBugFix; the largest latter component has 36,405 records across 529 problems. New CodeNet near-duplicate sensitivity is still pending. License fields are missing for all public and LLMBugFix records; official current card declarations are recorded separately, without silently filling original values.

Shared-worker preflight executed successfully inside existing GPU job 93054 on gpu02, selected visible device 1, A100-PCIE-40GB, PyTorch 2.5.1+cu118/CUDA 11.8. This used no new GPU reservation. ManyBugs and Bugs.jar metadata acquisition 93154 completed with pinned commits and cache-copy verification; source scenarios/tests remain unacquired. The separate `main_master` draft compiles; it is an audit-corrected checkpoint, not the completed journal manuscript.
