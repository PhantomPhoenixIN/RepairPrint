# RepairPrint

**What Source-Only Defect Observations Can and Cannot Support Across Diagnosis, Retrieval, and Repair**

RepairPrint studies the observability, information loss, transferability and downstream utility of 70 interpretable source observations across Python, Java, C and C++. It does not assume that classification or retrieval gains improve executed repair. Native benchmark categories, execution symptoms, mechanisms, patches and finite test outcomes remain distinct evidence.

The journal revision is **in progress**, not submission-ready. Original unfavorable results and extractor versions are preserved. See [research_audit.md](research_audit.md), [research_execution_plan.md](research_execution_plan.md), [known_issues.md](known_issues.md), and [RESEARCH_CONTEXT.md](RESEARCH_CONTEXT.md).

## Navigation

- `paper/main.tex`: preserved existing manuscript.
- `paper/main_master.tex` / `paper/main_master.pdf`: audit-corrected draft, including the new Java count study; journal revision incomplete.
- `src/repairprint/`: original v1, corrected v2, and candidate v3.1 extractors and analyses.
- `configs/experiments/`: frozen v1/v2 protocols and model revision pins.
- `experiment_registry.csv`: master task IDs, dependencies and explicit execution status.
- `existing_experiment_inventory.csv`: historical reported studies, with fresh verification tracked separately.
- `manuscript_claim_audit.csv`: exact TeX evidence units, with unverified links clearly marked as candidates.
- `research_execution/20261221/`: 18 journal-revision experiment families.
- `results/master_20261221/`: new audit outputs; original results are untouched.
- `REPRODUCE_MASTER.md`: safe current audit commands and remaining portability requirements.

Model weights, private/restricted inputs, raw datasets and machine-local caches are excluded from Git. Dataset/model manifests must give exact versions, checksums, licensing and acquisition instructions. Their presence in a working directory does not establish redistribution permission.

The project currently relies on local CPU and GPU environments. A fresh-host reproduction has not yet passed; the observed CPU lock alone is not a complete GPU installation specification.

The 2026-12-21 independent javac check exposed a numeric-literal bug in v3.1. Candidate v4 removes Java primitive `float` type tokens from that coordinate; a separate holdout matched all 492 eligible numeric counts. Original versions and negative outcomes remain preserved. This narrow check does not certify full extractor validity. See `research_execution/20261221/02_extractor_validation/java_disagreement_review.md`.
