"""Export bounded derived evidence and verify preservation; never export raw inputs."""
from datetime import datetime, timezone
import csv
import json
import logging
import os
from pathlib import Path
import shutil

from master_research_audit import atomic_text, digest, save_csv, save_json

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reproducibility/audit_20261221"


def main():
    logdir = ROOT / "logs/master_20261221"
    logdir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s RepairPrint_export %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(logdir / "artifact_export.log")])
    backup = ROOT / "artifacts/master_revision_backups/20261221T045535Z/manifest.json"
    originals = json.loads(backup.read_text())["files"]
    modified = [r["path"] for r in originals if not (ROOT / r["path"]).is_file() or digest(ROOT / r["path"]) != r["sha256"]]
    if modified:
        raise RuntimeError(f"Pre-change file preservation check failed: {modified}")
    exported, skipped = [], []
    bases = [ROOT / 'results/master_20261221', ROOT / 'results/master_20261222']
    paths = [(base, path) for base in bases for path in sorted(base.rglob('*'))]
    for base, path in paths:
        if not path.is_file() or path.suffix not in {".json", ".csv", ".tsv", ".txt", ".parquet", ".npy"}:
            continue
        # Individual author/timestamp distributions stay local until source licensing
        # and data release review; derived task predictions carry no source programs.
        if path.name == "population_distributions.csv" or path.stat().st_size > 20_000_000:
            skipped.append(dict(path=str(path.relative_to(ROOT)), reason="local detailed population metadata or size requires separate release review"))
            continue
        release_base = OUT if base.name == 'master_20261221' else OUT / 'continuations' / base.name
        target = release_base / path.relative_to(base)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        checksum = digest(path)
        if digest(target) != checksum:
            raise RuntimeError("Export checksum mismatch")
        exported.append(dict(source=str(path.relative_to(ROOT)), release=str(target.relative_to(ROOT)), bytes=path.stat().st_size, sha256=checksum))
    for cohort in ("public", "codenet"):
        for name in ("receipt.json", "changed_coordinates.csv"):
            path = ROOT / f"data/processed_v4/{cohort}/{name}"
            if path.exists():
                target = OUT / "feature_cache_manifests_v4" / cohort / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, target)
                exported.append(dict(source=str(path.relative_to(ROOT)), release=str(target.relative_to(ROOT)), bytes=path.stat().st_size, sha256=digest(path)))
    manifest_source = ROOT / "data/manifests/downloads.json"
    shutil.copy2(manifest_source, OUT / "legacy_public_downloads.json")
    save_json(OUT / "preservation_verification.json", dict(status="Completed", checked_prechange_files=len(originals), modified_files=modified,
              backup_manifest_sha256=digest(backup), checked_utc=datetime.now(timezone.utc).isoformat(),
              scope="All files in the pre-change source/manuscript/annotation/metadata snapshot; raw large artifacts preserved in place, not all rehashed"))
    save_json(OUT / "export_index.json", dict(created_utc=datetime.now(timezone.utc).isoformat(), files=exported, excluded=skipped,
              scope="Derived results, predictions, protocols and input digests only; no raw sources/datasets/weights/candidate cache or reference-paper PDF"))
    # Record narrow substudies separately from their broader scientific families.
    children = [
        ("EXT03_JAVA001", "02_extractor_validation", "Independent javac 15-coordinate check on 500 selected Java sources", "results/master_20261221/02_extractor_validation/java_javac_v1/complete.json"),
        ("EXT03_NUMERIC001", "02_extractor_validation", "Separately selected numeric-only v4 Java holdout", "results/master_20261221/02_extractor_validation/java_numeric_holdout_v1/complete.json"),
        ("EXT05_V4_CACHE", "02_extractor_validation", "Versioned v4 narrow numeric correction and full cache rebuild", "results/master_20261221/02_extractor_validation/v4_rebuild_receipt.json"),
        ("CLS01_V4_PRIMARY", "05_classification", "Five-seed CodeNet selected/full primary propagation and exact buckets", "results/master_20261221/05_classification/codenet_v4/receipt.json"),
        ("DAT02_DIGEST", "03_data_integrity", "Raw/fixed/pair digest, recorded alias, component and primary split audit", "results/master_20261221/03_data_integrity/record_audit/summary.json"),
        ("REAL02_METADATA", "10_real_world_validation", "ManyBugs and Bugs.jar top-level metadata acquisition only", "results/master_20261221/03_data_integrity/BugsJar_metadata.json"),
    ]
    for file in ("experiment_registry.csv", "experiment_completion_matrix.csv"):
        rows = list(csv.DictReader((ROOT / file).open()))
        index = {row["experiment_id"]: row for row in rows}
        full_receipt = ROOT / "results/master_20261221/04_representation_baselines/qwen_decoder_full_receipt.json"
        if "REP02_DECODER_CACHE" in index and full_receipt.exists():
            completed = json.loads(full_receipt.read_text())
            invalidation = ROOT / 'results/master_20261221/04_representation_baselines/decoder_v1_validity.json'
            if invalidation.exists() and json.loads(invalidation.read_text()).get('status') == 'Failed':
                index['REP02_DECODER_CACHE'].update(status='Failed', exit_status='0',
                    evidence=str(invalidation.relative_to(ROOT)),
                    blocker='Execution exited zero but vectors are non-finite; v1 efficacy endpoints invalid. Corrected v2 cache and endpoints tracked separately')
            elif completed.get("status") == "Completed" and completed.get("rows") == 256273:
                index["REP02_DECODER_CACHE"].update(status="Completed", exit_status="0",
                    evidence=str(full_receipt.relative_to(ROOT)),
                    blocker="Representation cache complete; supervised and transfer comparisons remain pending")
        for ident in ("EXT03", "EFF01"):
            index[ident]["status"] = "Planned"
            index[ident]["blocker"] = "Narrow substudy complete; broader required family remains unexecuted"
        projected = ROOT / 'results/master_20261222/projected_comparisons_v1/matrix.complete.json'
        if 'CLS04_PROJECTED_V1' in index and projected.exists():
            receipt = json.loads(projected.read_text())
            if receipt.get('status') == 'Completed' and receipt.get('complete') == receipt.get('total') == 90:
                index['CLS04_PROJECTED_V1'].update(status='Completed', exit_status='0',
                    evidence=str(projected.relative_to(ROOT)),
                    blocker='Prepared projected matrix complete; optional data-budget controls and broader parent acceptance remain open')
        for ident, family, objective, evidence in children:
            receipt = ROOT / evidence
            if not receipt.exists() or json.loads(receipt.read_text()).get("status") != "Completed":
                raise RuntimeError(f"Substudy lacks completion evidence: {ident}")
            row = dict(experiment_id=ident, family=family, objective=objective, status="Completed", dependencies="",
                       resource="CPU", evidence=evidence, exit_status="0", blocker="Narrow scope only; parent acceptance gate remains open", legacy_evidence_status="fresh_execution")
            if ident in index:
                index[ident].update(row)
            else:
                rows.append(row)
        save_csv(ROOT / file, rows)
    logging.info("RUN_STATUS=SUCCESS exported=%d original_snapshot_files_preserved=%d", len(exported), len(originals))


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        logging.getLogger(__name__).exception("RUN_STATUS=FAILED")
        raise
