# Source and license review — incomplete

Checked official sources on 2026-12-21. Current declared metadata is not automatically evidence of the license at every frozen historical revision, and top-level benchmark metadata does not establish the license of every included project.

| Artifact | Official source | Current observed declaration / action |
|---|---|---|
| DebugBench | https://huggingface.co/datasets/Rtian/DebugBench | Card declares Apache-2.0; frozen input revision is 9806535e4bc7f6b64caf672ab7104861e419c726; verify historical notice before redistribution |
| HumanEvalPack | https://huggingface.co/datasets/bigcode/humanevalpack | Card declares MIT; frozen parquet conversion revision 1a9ac0260531f178a2c5b35790c8ce2d76b6555a; verify required notices |
| CodeNet | https://github.com/IBM/Project_CodeNet | Original source repository verified; data/component license and acquisition manifest still require completion |
| LLMBugFix | Existing local source/status provenance | Original upstream redistribution permission and judge equivalence remain unresolved |
| QuixBugs | Existing local provenance | Exact original revision/license reconciliation remains open |
| BugsInPy / Defects4J | Existing pinned manifests | Metadata and selected historical reproductions exist; benchmark/framework and individual project licenses must remain distinct |
| ManyBugs | https://people.cs.umass.edu/~brun/repairbenchmarks/ | Original benchmark page declares BSD; acquired squaresLab/ManyBugs metadata commit 68a7b7b3d46de18890e05089c4ece05746ada920; scenario/archive/component review remains |
| Bugs.jar | https://github.com/bugs-dot-jar/bugs-dot-jar | Top-level metadata acquired at 84107172868b44295d2d7a664ce0f139a48990a3; project submodules and their licenses not acquired/verified |
| CodeRankEmbed candidate | https://huggingface.co/nomic-ai/CodeRankEmbed | Card declares MIT; model pinned at 3c4b60807d71f79b43f3c4363786d9493691f8b1; no weights downloaded or RepairPrint outcomes evaluated |
| PyTorch CUDA compatibility | https://pytorch.org/get-started/previous-versions/ | Official 2.5.1/0.20.1/2.5.1 cu118 recipe matches the inspected working stack; actual shared-allocation CUDA preflight passed |

The new record audit found the original `license` field missing for all 4,744 public records and 109,930 LLMBugFix records. Preserve those missing values in original data. Augment provenance in a separately versioned manifest after historical-source checks; do not silently fill missing licenses from current cards. Author/project/timestamp missingness is also reported in the local population audit.

The GitHub checkpoint includes project code, author-produced manuscripts/figures, protocols, identifiers/digests, derived aggregate results and audit metadata. It excludes original datasets, model weights, source/candidate caches and unrelated reference-paper PDFs. The observed installed-package license table is metadata, not a completed transitive license audit. No project-wide software license has been invented on behalf of the author.
