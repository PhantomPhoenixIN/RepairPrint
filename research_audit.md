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

The interactive PBS allocation requests **one CPU and 4 GB**, despite a 56-core affinity mask and large host RAM. New sustained work must use its own requested PBS resources. Local `nvidia-smi` is unavailable. PBS reported all six GPUs allocated; shared TrajCode jobs 93134 and 93054 were running, with held successors 93135 and 93058. These are observations subject to change, not RepairPrint allocations. Reuse the existing pool for ready GPU tasks; preserve its workers and controller.

The first detached read-only CPU audit is job **93145.hn01**. Its independently recorded outcome, existing-test replay, frozen hashes, feature-cache hashes and prediction-level replays will determine what can be marked verified.

## Claim-audit limitation

`manuscript_claim_audit.csv` indexes exact paragraphs/table rows across recursive TeX inputs. Artifact suggestions are explicitly keyword candidates. Atomic claim separation, correct evidence attachment, source verification and statistical adjudication remain pending. No sentence-level audit is claimed complete.
