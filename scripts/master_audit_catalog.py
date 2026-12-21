"""Create the initial research catalog without rewriting historical evidence.

Claim extraction is exhaustive at TeX paragraph/table-row level, deliberately
not an automated assertion that each scientific claim has been verified.
"""
from pathlib import Path
import csv
import hashlib
import json
import logging
import re
from datetime import datetime, timezone

from master_research_audit import atomic_text, save_csv, save_json

ROOT = Path(__file__).resolve().parents[1]
STAMP = "20261221"
BASE = ROOT / "research_execution" / STAMP
FAMILIES = ["01_audit", "02_extractor_validation", "03_data_integrity", "04_representation_baselines",
            "05_classification", "06_transferability", "07_retrieval", "08_program_repair", "09_oracle_retrieval",
            "10_real_world_validation", "11_collision_analysis", "12_information_loss", "13_robustness",
            "14_statistics", "15_qualitative_analysis", "16_efficiency", "17_manuscript", "18_reproducibility"]

TASKS = [
 ("AUD01",0,"Preserve baseline; inventory all files and receipts; inspect Git history","", "CPU"),
 ("AUD02",0,"Reproduce frozen and corrected reported endpoints from per-instance outputs","AUD01", "CPU"),
 ("AUD03",0,"Adjudicate every manuscript claim, table, caption and included appendix","AUD02", "CPU/research review"),
 ("EXT01",1,"Specify all 70 coordinate count/span/NA/recovery semantics before new validation","AUD01", "CPU/research review"),
 ("EXT02",1,"Complete 12-case applicability grid for every supported feature-language combination","EXT01", "CPU"),
 ("EXT03",1,"Independent parser checks on hundreds of real sources per supported language; malformed sources separately","EXT01", "CPU"),
 ("EXT04",1,"Prepare blinded annotation package; genuine expert annotation and adjudication if available","EXT01", "external human requirement"),
 ("EXT05",1,"Freeze final authoritative extractor only after validation; rebuild affected caches and compare versions","EXT02;EXT03", "CPU"),
 ("DAT01",2,"Verify provenance, exact versions, licenses, transformations and native label semantics","AUD01", "CPU/web"),
 ("DAT02",2,"Audit exact/fixed/pair/normalized/task/description/project/trajectory/cross-dataset aliases","DAT01", "CPU"),
 ("DAT03",2,"Scalable CodeNet near-duplicate verification and predeclared threshold sensitivity","DAT02", "CPU"),
 ("DAT04",2,"Publish connected-component statistics and immutable leakage-audited split manifests","DAT03", "CPU"),
 ("REP01",3,"Implement and validate lexical, character, AST n-gram, complexity, control/data-flow controls","EXT05;DAT04", "CPU"),
 ("REP02",3,"Verify existing pretrained embeddings and choose stronger public model before test access","DAT01", "GPU"),
 ("REP03",3,"Fixed learner/dimension/data/hyperparameter/compute and full-capacity comparison protocols","REP01;REP02", "CPU/GPU"),
 ("CLS01",4,"Five grouped seeds with common development budgets across five learner families","REP03", "CPU/GPU"),
 ("CLS02",4,"DebugBench parsable/syntax-excluded/logic/subtype/single-multiple/length/language controls","CLS01", "CPU"),
 ("CLS03",4,"CodeNet all-status/failure-only/binary/category/language/metadata strata","CLS01", "CPU"),
 ("CLS04",4,"Full per-class metrics/confusions and separate initialization versus split variation","CLS01", "CPU"),
 ("TRA01",5,"Native-target language/task/origin transfer with five grouped seeds","DAT04;CLS01", "CPU/GPU"),
 ("TRA02",5,"External target eligibility, temporal exposure and untouched holdout declaration","DAT01", "CPU/web"),
 ("RET01",6,"Replay query-level MRR/AP/recall, relevance densities and zero-relevant populations","AUD02", "CPU"),
 ("RET02",6,"Repeat retrieval under final extractor with versioned selections and native endpoints","EXT05;DAT04", "CPU/GPU"),
 ("APR01",7,"Verify candidate/grade digests, sandbox eligibility, model revisions and precision","AUD01", "CPU/GPU"),
 ("APR02",7,"Replication across additional feasible model/language combinations and matched prompt forms","APR01;EXT05", "GPU/CPU sandbox"),
 ("APR03",7,"Test classification/retrieval association with repair utility without target leakage","RET02;APR02", "CPU"),
 ("ORA01",8,"Declare oracle mechanism/action/behavior relevance and construction rules before generation","DAT01;APR01", "research review"),
 ("ORA02",8,"Oracle versus retrieved/random/no-example/length-matched repair and distractor controls","ORA01", "GPU/CPU sandbox"),
 ("REAL01",9,"Verify BugsInPy/Defects4J source pairs, historical triggers and build adaptations","DAT01", "CPU sandbox"),
 ("REAL02",9,"Verify and acquire suitable C/C++ developer defects plus additional patch corpus","TRA02", "CPU/web"),
 ("REAL03",9,"Broader project sensitivity and full historical-suite reproduction where feasible","REAL01;REAL02;EXT05", "CPU sandbox"),
 ("COL01",10,"Final-version exact full/selected-vector buckets, entropy and sample oracle","EXT05;DAT04", "CPU"),
 ("COL02",10,"Review real collision witnesses and preserve unknown causal mechanisms","COL01", "CPU/research review"),
 ("INF01",11,"Formalize discarded information and source/specification/patch/behavior/feedback boundaries","EXT01", "research review"),
 ("INF02",11,"Compare extra evidence in separately named extensions without redefining original 70","INF01;EXT05", "CPU/GPU"),
 ("ROB01",12,"Broader executed preserving transformations and defect-inducing families across four languages","EXT01", "CPU sandbox"),
 ("ROB02",12,"Finite-domain/property witnesses, invariance/sensitivity rates and grouped uncertainty","ROB01", "CPU sandbox"),
 ("STA01",13,"Timestamp/hash analysis protocol; mark old populations exploratory; reserve untouched external data","AUD01;DAT01", "research review"),
 ("STA02",13,"Paired group inference, seed decomposition, family-wise multiplicity, effect sizes and limits","CLS04;RET02;APR02", "CPU"),
 ("QUAL01",14,"Complete original 180-case coding with evidence, inclusion rules and uncertainty","AUD03", "research review"),
 ("QUAL02",14,"Independent expert coding/agreement only if real annotators available","QUAL01", "external human requirement"),
 ("EFF01",15,"Resource instrumented pilots and hardware preflight inside actual allocations","AUD01", "CPU/GPU"),
 ("EFF02",15,"Matched repeated extraction/training/embedding/retrieval/generation cost studies","EFF01;REP03", "CPU/GPU"),
 ("MAN01",16,"Restructure journal manuscript around observability and conditional downstream utility","AUD03;STA02;QUAL01", "research review"),
 ("MAN02",16,"Verify bibliography/novelty, all numerical claims, generated figures and independent critique","MAN01", "CPU/web/research review"),
 ("REC01",17,"Portable pinned CPU/GPU environments, compilers, licenses, models and dataset acquisition manifests","DAT01", "CPU/web"),
 ("REC02",17,"Detached scheduler, resume interruption tests, shared GPU pool and two-hour controller integration","AUD01", "CPU/GPU"),
 ("REC03",17,"Clean-room reproduction and GitHub release of redistributable artifacts","REC01;MAN02", "CPU/GPU"),
]


def main():
    BASE.mkdir(parents=True, exist_ok=True)
    for name in FAMILIES:
        folder = BASE / name
        folder.mkdir(exist_ok=True)
        atomic_text(folder / "README.md", f"# {name}\n\nTasks are recorded in `../../../experiment_registry.csv`. New results belong in `results/master_{STAMP}/{name}/`. Planned work is not a result. Preserve legacy v1/v2/v3 evidence.\n")
    with (ROOT / "EXPERIMENT_COMPLETENESS_MATRIX.csv").open(newline="") as handle:
        legacy = list(csv.DictReader(handle))
    inventory = []
    for index, row in enumerate(legacy, 1):
        folder = None
        refs = []
        for value in row["evidence"].split(";"):
            path = Path(value)
            if len(path.parts) == 1 and folder is not None:
                path = folder / path
            elif len(path.parts) > 1:
                folder = path.parent
            refs.append(dict(path=str(path), exists=(ROOT / path).exists()))
        inventory.append(dict(experiment_id=f"LEGACY{index:03d}", experiment=row["study"],
                              reported_status=row["status"], current_verification="Pending fresh audit; not promoted from filename/receipt alone",
                              extractor_version="mixed_or_unspecified_requires_receipt_adjudication",
                              artifacts=";".join(r["path"] for r in refs), missing_artifacts=";".join(r["path"] for r in refs if not r["exists"]),
                              limitation=row["limitation"]))
    save_csv(ROOT / "existing_experiment_inventory.csv", inventory)
    registry = [dict(experiment_id=ident, family=FAMILIES[family], objective=objective, status="Planned",
                     dependencies=deps, resource=resource, evidence="", exit_status="", blocker="", legacy_evidence_status="not_assumed")
                for ident, family, objective, deps, resource in TASKS]
    registry[0]["status"] = "Running"
    registry[0]["evidence"] = "results/master_20261221/01_audit; PBS 93145.hn01; artifacts/master_revision_backups/20261221T045535Z"
    registry[1]["status"] = "Running"
    registry[1]["evidence"] = "PBS 93145.hn01 read-only replay stages"
    save_csv(ROOT / "experiment_registry.csv", registry)
    save_csv(ROOT / "experiment_completion_matrix.csv", registry)
    claims = []
    section = "Front matter"
    subsection = ""
    visited = set()

    def read_tex(path):
        nonlocal section, subsection
        path = path.resolve()
        if path in visited:
            return
        visited.add(path)
        lines = path.read_text().splitlines(keepends=True)
        block, start = [], 1

        def flush():
            if not block:
                return
            text = "".join(block).rstrip("\n")
            if text.strip():
                refs = []
                lower = (section + " " + text).lower()
                for marker, evidence in (("debugbench", "results/debugbench/multiseed_results.csv"),
                     ("codenet", "results/codenet/multiseed_results.csv"),
                     ("retrieval", "results/retrieval/per_query.csv"),
                     ("repair", "results/repair/per_task.csv"),
                     ("extractor", "results/revision_v3/extractor/feature_manifest_summary.json"),
                     ("historical", "results/revision_v3/external/")):
                    if marker in lower:
                        refs.append(evidence)
                datasets = [d for d in ("DebugBench", "CodeNet", "LLMBugFix", "HumanEvalFix", "QuixBugs", "BugsInPy", "Defects4J") if d.lower() in lower]
                claims.append(dict(claim_id=f"MCA{len(claims)+1:04d}", manuscript_section=section,
                    subsection=subsection, source_file=str(path.relative_to(ROOT)), source_line=start,
                    exact_claim=text, supporting_dataset=";".join(datasets) or "requires_adjudication",
                    experiment_identifier="requires_adjudication", result_artifact=";".join(refs),
                    artifact_link_status="section_keyword_candidates_only_not_verified_support",
                    extractor_version="requires_sentence_level_version_adjudication", model_version="requires_receipt_adjudication",
                    statistical_support="requires_endpoint_specific_review", verification_status="Pending",
                    unit="exact_TeX_block_or_table_row",
                    required_corrective_action="Separate atomic claims; check evidence, version, population, numeric rounding and uncertainty; mark nonempirical units explicitly"))
            block.clear()

        for line_number, line in enumerate(lines, 1):
            heading = re.search(r"\\(section|subsection)\*?\{([^}]+)\}", line)
            include = re.search(r"\\input\{([^}]+)\}", line)
            if heading or include or not line.strip() or "\\\\" in line:
                flush()
            if heading:
                if heading[1] == "section":
                    section, subsection = heading[2], ""
                else:
                    subsection = heading[2]
            elif include:
                target = path.parent / (include[1] if include[1].endswith(".tex") else include[1] + ".tex")
                read_tex(target)
            elif line.strip() and not line.lstrip().startswith("%"):
                if not block:
                    start = line_number
                block.append(line)
                if "\\\\" in line:
                    flush()
        flush()

    read_tex(ROOT / "paper/main.tex")
    save_csv(ROOT / "manuscript_claim_audit.csv", claims)
    save_json(BASE / "claim_extraction_coverage.json", dict(created_utc=datetime.now(timezone.utc).isoformat(),
              files=[str(p.relative_to(ROOT)) for p in sorted(visited)], units=len(claims), verified_claims=0,
              coverage="All included TeX paragraph/table-row units; not yet a completed atomic sentence-level scientific audit",
              source_hashes={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(visited)}))
    print(json.dumps(dict(legacy_experiments=len(inventory), planned_tasks=len(registry), manuscript_units=len(claims), tex_files=len(visited))))


if __name__ == "__main__":
    logdir = ROOT / "logs/master_20261221"
    logdir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s RepairPrint_catalog %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(logdir / "catalog.log")])
    try:
        logging.info("Creating initial catalog; rerunning replaces only generated initial catalogs")
        main()
        logging.info("RUN_STATUS=SUCCESS")
    except BaseException:
        logging.exception("RUN_STATUS=FAILED")
        raise
