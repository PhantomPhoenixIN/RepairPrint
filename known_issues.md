# Known issues and scientific gates

| ID | Issue | Required resolution | Current status |
|---|---|---|---|
| K01 | v1 counts C++ null and Python yield twice | Preserve v1; verify v2/v3 corrected caches and all dependent effects | Existing correction; fresh replay running |
| K02 | Python interpolation and walrus omissions before v3.1 | Verify v3.1 definitions, independent holdouts and cache/source hashes | Candidate correction; not final authority |
| K03 | Nested, adjacent, confusable, malformed, recovery and span coverage incomplete | Feature-language applicability grid and independent fixtures | Open |
| K04 | Independent AST audit concentrated on Python | Independent C/C++/Java mechanisms and hundreds of real programs per language | Open |
| K05 | Mixed extractor versions across manuscript | Per-claim provenance and synchronized final tables | Open |
| K06 | Lang-6 trigger statement stale in qualitative text | Reconcile v3 receipt and update versioned manuscript | Open |
| K07 | C++ normalized pass@1 0.242 versus 0.243 | Recalculate from per-task counts, declare rounding policy | Open |
| K08 | Historical GPU environment has local file dependencies and cross-project imports | Portable pins, project-local helpers and clean-host reproduction | Open |
| K09 | Legacy smoke/replay main functions overwrite old outputs | Use read-only imports/new output roots; document legacy writer hazards | Avoided in new audit |
| K10 | CodeNet lacks equivalent comprehensive near-duplicate pass | Scalable candidates, exact similarity verification, threshold sensitivity and connected components | Open |
| K11 | Benchmark exposure to pretrained models unknown | Separate duplicate analysis from contamination; document reliable cutoff evidence only | Open |
| K12 | Existing inspected populations cannot become retrospectively confirmatory | Freeze prospective protocols and reserve untouched external populations | Open |
| K13 | Human annotation absent | Preserve package; invite genuine experts; no invented agreement | External requirement |
| K14 | Fixed-budget baseline and prompt studies have narrow scope | Comparable grouped development budgets, stronger representations, oracle example study | Open |
| K15 | LLMBugFix one-case status judge lacks CodeNet parity | Preserve native labels and descriptive interpretation | Open |
| K16 | Historical triggers differ from full historical suites | Report adaptations; broaden projects and suite execution where feasible | Open |
| K17 | Shared GPU pool already active for another project | Route ready tasks through existing inbox and preserve allocations | Inspection completed; no duplicate allocation |
| K18 | Full pre-change file/data content validation incomplete | Inventory all files; hash large artifacts in scheduled bounded stages | Audit running |
| K19 | Current CPU requirements omit broader requested libraries | Capture working environment; official compatibility verification before proposed installation | Open |
| K20 | Acceptance cannot be inferred from receipt existence | Validate artifacts, metrics, input digests, exit status and scientific scope separately | Required throughout |
| K21 | Java float primitive type counted as numeric literal through shared Python node name | Separately versioned v4 correction, independent holdout, cache rebuild and downstream impact | Narrow fix/holdout/caches/primary CodeNet complete; full authority/secondary transfer pending |
| K22 | Independent Java branch/assignment/try contracts disagree with frozen grammar coverage | Preserve raw disagreements, specify intended semantics, test separately held-out examples | Open; do not redefine contracts to manufacture agreement |
| K23 | New Java driver initially reused temporary sample filenames across studies | Isolate future caches by run; preserve both selected-source sets and verify hashes | Fixed; both 500-source caches verified against frozen records; outcomes unchanged |
| K24 | Largest existing CodeNet/LLMBugFix component contains 36,405 records and 529 problems | Report component and split composition; include appropriate grouping sensitivity | Quantified; sensitivity remains open |


## Critical — decoder-v1 non-finite embeddings (2026-12-21)

The operational pilot and 256,273-row cache finished without a numerical-value gate. The first 512-row shard contains 512 all-NaN vectors, and the DebugBench classifier matrix is non-finite. Generic median imputation silently turned empty neural columns into zeros, so majority-class qwen_decoder scores are invalid evidence of model effectiveness. Every dependent qwen_decoder classification/paired-statistics endpoint and retrieval preparation 93228 is invalidated. Original caches, receipts, predictions and failed preparation are retained. An exhaustive per-shard audit and five-variant numerical GPU pilot are queued; bfloat16/SDPA v2 extraction is gated on finite/unit vectors and float32 agreement. The exact root cause is unverified pending that pilot. Current prompt generation uses no decoder embedding cache and its valid pilot executions remain separate.

See `results/master_20261221/04_representation_baselines/decoder_v1_validity.json`; future derived exports carry this notice. Original GPU exit status zero is retained as execution history, not scientific validity. Valid non-decoder classifier fits remain usable. No decoder comparison should enter the manuscript until corrected caches and dependent fits pass validation.


Decoder correction update: the five-variant numerical pilot reproduced non-finite float16/eager hidden states while float16/SDPA, bfloat16/eager, bfloat16/SDPA and float32/eager were finite with complete checkpoint loading. Preferred bfloat16/SDPA passed all eight finite/unit/repetition checks and minimum cosine 0.9999876 against float32. Full v2 cache construction and affected refits run independently; this validates the pilot condition, not an exact internal floating-point failure mechanism or full completed cache.

The first synthetic source/contract grouping omitted language, pooling identical C/C++ text and duplicating pair counts. Version2 groups by language and source hash and has20 exact-source conflict groups; v1 output and validity notice remain preserved. A separate replay verifies reconstructed source bytes and all1,032 controlled feature/witness records.
