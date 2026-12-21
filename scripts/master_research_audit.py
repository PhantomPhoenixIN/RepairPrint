"""Read-only audit of legacy evidence; all outputs go to a new run directory.

This program never calls legacy main() functions, some of which overwrite
historical matrices. A receipt proves this audit ran, not scientific acceptance.
"""
from __future__ import annotations

import argparse
import ast
import csv
import fcntl
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import importlib.metadata as metadata
import importlib.util
import inspect
import io
import json
import logging
import os
from pathlib import Path
import platform
import resource
import shutil
import subprocess
import sys
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
LOG = logging.getLogger("RepairPrint_audit")


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def atomic_text(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.part")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        handle.write(value)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def save_json(path, value):
    atomic_text(path, json.dumps(value, indent=2, default=str) + "\n")


def save_csv(path, rows, fields=None):
    buffer = io.StringIO(newline="")
    rows = list(rows)
    writer = csv.DictWriter(buffer, fieldnames=fields or list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    atomic_text(path, buffer.getvalue())


def command(argv, timeout=45):
    try:
        result = subprocess.run(argv, cwd=ROOT, capture_output=True, text=True, timeout=timeout)
        return dict(argv=argv, exit_code=result.returncode, stdout=result.stdout, stderr=result.stderr)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return dict(argv=argv, exit_code=None, error=str(exc))


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def environment(out):
    packages = []
    for dist in metadata.distributions():
        info = dist.metadata
        packages.append(dict(name=info["Name"], version=dist.version,
                             license=info.get("License-Expression") or info.get("License") or "unresolved",
                             requires_python=info.get("Requires-Python", "unrecorded")))
    packages.sort(key=lambda row: row["name"].lower())
    save_csv(out / "installed_cpu_dependencies.csv", packages)
    atomic_text(out / "requirements-cpu-observed.txt", "".join(f'{p["name"]}=={p["version"]}\n' for p in packages))
    probes = [["qstat", "-u", os.environ.get("USER", "swaminathanj")], ["qstat", "-Qf", "gpuq"],
              ["pbsnodes", "-aSj"], ["gcc", "--version"], ["g++", "--version"],
              ["java", "-version"], ["javac", "-version"], ["mvn", "--version"],
              ["clang", "--version"], ["bwrap", "--version"], ["pdflatex", "--version"],
              ["git", "log", "--oneline", "-5"], ["nvidia-smi"]]
    settings = {key: os.environ.get(key) for key in
                ("PBS_JOBID", "PBS_NCPUS", "NCPUS", "OMP_NUM_THREADS", "CUDA_VISIBLE_DEVICES")}
    save_json(out / "environment.json", dict(timestamp_utc=datetime.now(timezone.utc).isoformat(),
              hostname=platform.node(), python=sys.version, executable=sys.executable,
              platform=platform.platform(), cpu_affinity=sorted(os.sched_getaffinity(0)),
              pbs_environment=settings, disk=shutil.disk_usage(ROOT)._asdict(),
              meminfo=Path("/proc/meminfo").read_text(), probes=[command(argv) for argv in probes],
              gpu_inventory_status="Must be measured inside an allocated GPU worker; no local CUDA assumption"))
    LOG.info("Recorded CPU environment and PBS allocation state")


def inventory(out):
    rows, parsed, receipts, errors = [], [], [], []
    excluded = {".git", ".venv", "__pycache__", "master_revision_backups"}
    for base, dirs, names in os.walk(ROOT, followlinks=False):
        dirs[:] = sorted(d for d in dirs if d not in excluded and not d.startswith("master_"))
        for name in sorted(names):
            path = Path(base) / name
            rel = path.relative_to(ROOT)
            if path.is_symlink():
                rows.append(dict(path=str(rel), bytes=0, modified_ns=path.lstat().st_mtime_ns,
                                 sha256="", verification="symlink_not_followed", target=os.readlink(path)))
                continue
            try:
                stat = path.stat()
                # Read source/configuration/receipts/logs completely; inventory large data without
                # treating a size or filename as proof of semantic validity.
                is_text = path.suffix in {".py", ".md", ".tex", ".bib", ".pbs", ".sh", ".yaml", ".toml", ".lock"}
                small = stat.st_size <= 1024 * 1024
                hashed = is_text or small
                checksum = digest(path) if hashed else ""
                rows.append(dict(path=str(rel), bytes=stat.st_size, modified_ns=stat.st_mtime_ns,
                                 sha256=checksum, verification="content_hashed" if hashed else "metadata_only_content_pending", target=""))
                if path.suffix == ".py" and rel.parts[0] in {"src", "scripts", "tests", "content", "run_on_astra"}:
                    try:
                        text = path.read_text()
                        tree = ast.parse(text)
                        imports = sorted({node.module or "" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)})
                        parsed.append(dict(path=str(rel), syntax="valid", imports=";".join(imports),
                                           absolute_project_dependency=int("/home/swaminathanj/research_artifacts/" in text),
                                           main_overwrite_risk=int("EXPERIMENT_COMPLETENESS_MATRIX.csv" in text or "CLAIM_EVIDENCE_MATRIX.csv" in text)))
                    except (ValueError, SyntaxError, UnicodeError) as exc:
                        errors.append(dict(path=str(rel), error=str(exc)))
                if name in {"receipt.json", "summary.json", "hybrid_gpu_receipt.json", "feature_manifest_summary.json"} or name.startswith("generation_receipt"):
                    try:
                        data = json.loads(path.read_text())
                        version = data.get("extractor_version", data.get("extractor", "not_explicit_in_receipt"))
                        receipts.append(dict(path=str(rel), sha256=checksum or digest(path),
                                             extractor_version=version, receipt=json.dumps(data, sort_keys=True)))
                    except (ValueError, UnicodeError) as exc:
                        errors.append(dict(path=str(rel), error=str(exc)))
            except OSError as exc:
                errors.append(dict(path=str(rel), error=str(exc)))
            if len(rows) and len(rows) % 5000 == 0:
                LOG.info("Inventoried %d files", len(rows))
    save_csv(out / "file_inventory.csv", rows)
    save_csv(out / "source_static_inventory.csv", parsed, ["path", "syntax", "imports", "absolute_project_dependency", "main_overwrite_risk"])
    save_csv(out / "receipt_inventory.csv", receipts, ["path", "sha256", "extractor_version", "receipt"])
    save_json(out / "inventory_errors.json", errors)
    save_json(out / "inventory_summary.json", dict(files=len(rows), bytes=sum(r["bytes"] for r in rows),
              content_hashed=sum(bool(r["sha256"]) for r in rows), source_files_parsed=len(parsed),
              receipts=len(receipts), errors=len(errors), excluded_directories=sorted(excluded),
              limitation="Static inventory is not a complete semantic review; large-file content checks remain pending"))
    LOG.info("Inventory complete files=%d receipts=%d errors=%d", len(rows), len(receipts), len(errors))
    if errors:
        raise RuntimeError("Inventory errors need review; see inventory_errors.json")


def checks(out):
    sys.path.insert(0, str(ROOT / "src"))
    hashes = []
    for line in (ROOT / "artifacts/initial_protocol.sha256").read_text().splitlines():
        expected, name = line.split(maxsplit=1)
        actual = digest(ROOT / name)
        hashes.append(dict(path=name, expected=expected, actual=actual, match=actual == expected))
    save_csv(out / "frozen_protocol_verification.csv", hashes)
    if not all(row["match"] for row in hashes):
        raise AssertionError("Frozen protocol hashes changed")
    tests = []
    for path in sorted((ROOT / "tests").glob("test_*.py")):
        module = load_module(path, path.stem)
        for name, function in inspect.getmembers(module, inspect.isfunction):
            if name.startswith("test_"):
                function()
                tests.append(dict(file=str(path.relative_to(ROOT)), test=name, status="passed"))
        suite = unittest.defaultTestLoader.loadTestsFromModule(module)
        stream = io.StringIO()
        result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
        if not result.wasSuccessful():
            raise AssertionError(stream.getvalue())
        if result.testsRun:
            tests.append(dict(file=str(path.relative_to(ROOT)), test=f"unittest_suite_{result.testsRun}_tests", status="passed"))
        LOG.info("Existing test module passed: %s", path.name)
    save_csv(out / "existing_test_results.csv", tests)
    replay = load_module(ROOT / "scripts/revision_audit.py", "legacy_replay_read_only")
    rows = replay.classification("debugbench") + replay.classification("codenet") + replay.retrieval() + replay.repair()
    save_csv(out / "legacy_endpoint_replay.csv", rows)
    # Do not call replay.main() or matrices(): they overwrite historical documentation.
    save_json(out / "legacy_replay_summary.json", dict(replayed_values=len(rows),
              max_absolute_difference=max(abs(r["replayed"] - r["published"]) for r in rows),
              scope="Frozen v1 normalized/TF-IDF classification, query-level retrieval, task-level repair arithmetic only"))
    LOG.info("Replayed %d frozen endpoints without changing legacy files", len(rows))


def version_replay(out):
    import pyarrow.parquet as pq
    from statistics import mean
    from repairprint.representation_v3 import VERSION
    from repairprint.representation import FAMILIES
    feature_checks, metric_checks = [], []
    for version in ("v2", "v3"):
        for cohort, dataset in (("public", "debugbench"), ("codenet", "codenet")):
            features = ROOT / f"data/processed_{version}/{cohort}/features.parquet"
            receipt = json.loads((features.parent / "receipt.json").read_text())
            expected = receipt.get("features_sha256")
            actual = digest(features)
            feature_checks.append(dict(version=version, cohort=cohort, file=str(features.relative_to(ROOT)),
                sha256=actual, expected_sha256=expected or "not_recorded", match=actual == expected if expected else "not_verifiable_from_receipt",
                rows=pq.ParquetFile(features).metadata.num_rows))
            if expected and actual != expected:
                raise AssertionError(f"Feature hash mismatch: {features}")
            folder = ROOT / f"results/revision_{version}/classification_corrected/{dataset}"
            with (folder / "per_seed.csv").open(newline="") as handle:
                official = {(int(r["seed"]), r["method"]): float(r["macro_f1"]) for r in csv.DictReader(handle)}
            counts = defaultdict(Counter)
            for batch in pq.ParquetFile(folder / "predictions.parquet").iter_batches(batch_size=65536):
                for row in batch.to_pylist():
                    counts[int(row["seed"]), row["method"]][row["label"], row["prediction"]] += 1
            for (seed, method), count in sorted(counts.items()):
                classes = sorted({truth for truth, _ in count})
                score = replay_f1(count, classes)
                expected_score = official[seed, method]
                delta = score - expected_score
                metric_checks.append(dict(version=version, dataset=dataset, seed=seed, method=method,
                                          replayed_macro_f1=score, reported_macro_f1=expected_score, difference=delta,
                                          rows=sum(count.values()), artifact=str((folder / "predictions.parquet").relative_to(ROOT))))
                if abs(delta) > 1e-12:
                    raise AssertionError(f"Classification mismatch {version}/{dataset}/{seed}/{method}")
            LOG.info("Verified %s %s feature hash and prediction-level metrics", version, dataset)
    save_csv(out / "feature_cache_verification.csv", feature_checks)
    save_csv(out / "versioned_classification_replay.csv", metric_checks)
    source_receipts = []
    for cohort in ("public", "codenet"):
        receipt = json.loads((ROOT / f"data/processed_v3/{cohort}/receipt.json").read_text())
        for key, source in (("v3_core_sha256", "representation_v3_core.py"), ("v3_wrapper_sha256", "representation_v3.py")):
            actual = digest(ROOT / "src/repairprint" / source)
            source_receipts.append(dict(cohort=cohort, source=source, expected=receipt[key], actual=actual, match=actual == receipt[key]))
    save_csv(out / "v3_source_receipt_verification.csv", source_receipts)
    if not all(row["match"] for row in source_receipts):
        raise AssertionError("v3 source does not match extraction receipt")
    spec = dict(candidate_version=VERSION, authority_status="candidate_pending_independent_validation",
                dimensions=len(FAMILIES), frozen_v1_preserved=True, sources=source_receipts,
                limitation="Do not declare v3.1 final until count/span/recovery validation gates pass")
    save_json(out / "extractor_candidate.json", spec)


def replay_f1(count, classes):
    from statistics import mean
    return mean(2 * count[label, label] / denominator if (denominator :=
                sum(count[t, label] for t in classes) + sum(count[label, p] for p in classes)) else 0.0 for label in classes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stage", choices=("environment", "inventory", "checks", "version_replay", "all"), default="all")
    args = parser.parse_args()
    out = args.output.resolve()
    if not out.is_relative_to(ROOT / "results"):
        parser.error("audit output must be inside project results/")
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / "audit.lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    logdir = ROOT / "logs/master_20261221"
    logdir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s pid=%(process)d %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(logdir / "audit.log")])
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT / "src"))
    started = time.monotonic()
    timestamp = datetime.now(timezone.utc).isoformat()
    stages = ("environment", "inventory", "checks", "version_replay") if args.stage == "all" else (args.stage,)
    LOG.info("argv=%s python=%s host=%s cwd=%s PBS_JOBID=%s", sys.argv, sys.executable, platform.node(), ROOT, os.getenv("PBS_JOBID"))
    source_digest = digest(__file__)
    try:
        for name in stages:
            marker = out / f"{name}.complete.json"
            if marker.exists():
                saved = json.loads(marker.read_text())
                if saved.get("script_sha256") == source_digest and all((out / p).is_file() and digest(out / p) == sha for p, sha in saved.get("outputs", {}).items()) and saved.get("outputs"):
                    LOG.info("Validated saved stage; skipping %s", name)
                    continue
                raise RuntimeError(f"Existing stage differs; choose a fresh output directory: {marker}")
            before = {p: p.stat().st_mtime_ns for p in out.iterdir() if p.is_file()}
            globals()[name](out)
            produced = {p.name: digest(p) for p in out.iterdir() if p.is_file()
                        and (p not in before or p.stat().st_mtime_ns != before[p])}
            if not produced:
                raise RuntimeError("No auditable stage output")
            save_json(marker, dict(stage=name, status="Completed", script_sha256=source_digest, outputs=produced,
                                  completed_utc=datetime.now(timezone.utc).isoformat(), pbs_job_id=os.getenv("PBS_JOBID")))
        usage = resource.getrusage(resource.RUSAGE_SELF)
        save_json(out / f"{args.stage}.run.json", dict(status="Completed", started_utc=timestamp,
                  ended_utc=datetime.now(timezone.utc).isoformat(), wall_seconds=time.monotonic() - started,
                  cpu_seconds=usage.ru_utime + usage.ru_stime, peak_host_rss_kib=usage.ru_maxrss,
                  gpu_hours=0, generated_tokens=0, precision="CPU arithmetic; no model inference",
                  script_sha256=source_digest, pbs_job_id=os.getenv("PBS_JOBID")))
        LOG.info("RUN_STATUS=SUCCESS outputs=%s", out)
    except BaseException:
        LOG.exception("RUN_STATUS=FAILED output=%s", out)
        raise


if __name__ == "__main__":
    main()
