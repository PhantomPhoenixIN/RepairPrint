"""Independent Java count validation with frozen definitions and resumable outputs."""
import argparse
from collections import Counter, defaultdict
import csv
import fcntl
import hashlib
import heapq
import io
import json
import logging
import math
import os
from pathlib import Path
import platform
import resource
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone

import pyarrow.parquet as pq
from repairprint.representation_v3 import VERSION, extract
from master_research_audit import atomic_text, digest, save_csv, save_json

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "research_execution/20261221/02_extractor_validation/java_oracle_protocol_v1.json"
OUT = ROOT / "results/master_20261221/02_extractor_validation/java_javac_v1"
LOG = logging.getLogger("RepairPrint_java_validation")


def wilson(successes, total):
    if not total:
        return [None, None]
    z = 1.959963984540054
    p = successes / total
    center = (p + z*z/(2*total)) / (1+z*z/total)
    radius = z * math.sqrt(p*(1-p)/total+z*z/(4*total*total)) / (1+z*z/total)
    return [max(0.0, center-radius), min(1.0, center+radius)]


def run_checked(argv):
    LOG.info("command=%s", argv)
    result = subprocess.run(argv, cwd=ROOT, capture_output=True, text=True, timeout=3600)
    if result.returncode:
        LOG.error("stdout=%s stderr=%s", result.stdout, result.stderr)
        result.check_returncode()
    return result


def main():
    global PROTOCOL, OUT, VERSION, extract
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--protocol", type=Path, default=PROTOCOL)
    cli.add_argument("--output", type=Path, default=OUT)
    cli.add_argument("--extractor", choices=("v3", "v4"), default="v3")
    args = cli.parse_args()
    PROTOCOL, OUT = args.protocol.resolve(), args.output.resolve()
    if args.extractor == "v4":
        from repairprint.representation_v4 import VERSION as version_v4, extract as extract_v4
        VERSION, extract = version_v4, extract_v4
    OUT.mkdir(parents=True, exist_ok=True)
    lock = (OUT / "run.lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    logdir = ROOT / "logs/master_20261221"
    logdir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s pid=%(process)d %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(logdir / "java_validation.log")])
    start, started_utc = time.monotonic(), datetime.now(timezone.utc).isoformat()
    protocol = json.loads(PROTOCOL.read_text())
    checksum_file = PROTOCOL.with_suffix(".sha256")
    expected = checksum_file.read_text().split()[0]
    if digest(PROTOCOL) != expected:
        raise RuntimeError("Frozen protocol changed")
    sources = [Path(__file__), ROOT / "content/files/RepairPrintJavaOracle.java",
               ROOT / "src/repairprint/representation_v3.py", ROOT / "src/repairprint/representation_v3_core.py",
               ROOT / "src/repairprint/representation.py"]
    if args.extractor == "v4":
        sources.append(ROOT / "src/repairprint/representation_v4.py")
    input_digests = {str(p.relative_to(ROOT)): digest(p) for p in sources}
    marker = OUT / "complete.json"
    if marker.exists():
        saved = json.loads(marker.read_text())
        if saved["protocol_sha256"] != expected or saved["source_digests"] != input_digests:
            raise RuntimeError("Existing completed run differs; version protocol/output before rerunning")
        if all(digest(OUT / p) == checksum for p, checksum in saved["outputs"].items()):
            LOG.info("Validated completed output, RUN_STATUS=SUCCESS")
            return
        raise RuntimeError("Saved result digest mismatch")
    LOG.info("python=%s version=%s host=%s PBS_JOBID=%s precision=integer_count seed=hash_sample", sys.executable, sys.version, platform.node(), os.getenv("PBS_JOBID"))
    freeze_path = OUT / f"protocol_freeze_{os.getenv('PBS_JOBID', 'local')}.json"
    save_json(freeze_path, dict(protocol_sha256=expected, source_digests=input_digests,
              frozen_before_sample_analysis_utc=datetime.now(timezone.utc).isoformat(), protocol=protocol))
    excluded = {r["sample_id"] for r in csv.DictReader((ROOT / "annotation/extractor_v2/sample_manifest.csv").open())}
    for manifest in protocol.get("exclude_manifests", []):
        with (ROOT / manifest).open() as handle:
            excluded.update(row["sample_id"] for row in csv.DictReader(handle))
    k = protocol["sample_size"]
    selected = []
    for batch in pq.ParquetFile(ROOT / "data/processed/codenet/records.parquet").iter_batches(
            columns=["sample_id", "dataset_id", "language", "buggy_code"], batch_size=4096):
        for row in batch.to_pylist():
            if row["dataset_id"] != "codenet" or row["language"] != "java" or not row["buggy_code"] or row["sample_id"] in excluded:
                continue
            salt = protocol.get("selection_salt", "RepairPrint-java-javac-20261221-v1")
            rank = int.from_bytes(hashlib.sha256((salt + ":" + row["sample_id"]).encode()).digest(), "big")
            item = (-rank, row["sample_id"], row["buggy_code"])
            if len(selected) < k:
                heapq.heappush(selected, item)
            elif item > selected[0]:
                heapq.heapreplace(selected, item)
    selected.sort(reverse=True)
    cache = ROOT / "cache/master_20261221" / OUT.name
    cache.mkdir(parents=True, exist_ok=True)
    manifest, filenames = [], []
    for index, (_, sample_id, source) in enumerate(selected):
        path = cache / f"sample_{index:04d}.java"
        atomic_text(path, source)
        filenames.append(str(path))
        manifest.append(dict(sample_id=sample_id, filename=path.name, source_sha256=hashlib.sha256(source.encode()).hexdigest()))
    save_csv(OUT / "selection.csv", manifest)
    atomic_text(cache / "files.txt", "\n".join(filenames) + "\n")
    oracle_file = OUT / "javac_counts.tsv"
    if not oracle_file.exists():
        javac_path = Path(shutil.which("javac")).resolve()
        tools = javac_path.parent.parent / "lib/tools.jar"
        compiler_command = ["javac"] + (["-cp", str(tools)] if tools.exists() else [])
        run_checked(compiler_command + ["-d", str(cache), str(ROOT / "content/files/RepairPrintJavaOracle.java")])
        classpath = str(cache) + (os.pathsep + str(tools) if tools.exists() else "")
        result = run_checked(["java", "-Xmx1024m", "-cp", classpath, "RepairPrintJavaOracle", str(cache / "files.txt")])
        atomic_text(oracle_file, result.stdout)
        atomic_text(OUT / "javac_stderr.txt", result.stderr)
    oracle = defaultdict(dict)
    for row in csv.DictReader(io.StringIO(oracle_file.read_text()), delimiter="\t"):
        oracle[row["file"]][row["coordinate"]] = (int(row["count"]), int(row["parse_errors"]))
    comparisons, skipped, program_match = [], [], []
    for record, (_, sample_id, source) in zip(manifest, selected):
        counts = oracle[record["filename"]]
        if not set(protocol["coordinates"]).issubset(counts):
            raise RuntimeError("Oracle output lacks predeclared coordinates")
        if any(error for _, error in counts.values()):
            skipped.append(dict(sample_id=sample_id, reason="javac_parse_error"))
            continue
        observed = extract(source, "java")[0]
        if observed["parser_error"]:
            skipped.append(dict(sample_id=sample_id, reason="tree_sitter_parse_error"))
            continue
        matches = []
        for coordinate in protocol["coordinates"]:
            count, _ = counts[coordinate]
            match = observed[coordinate] == count
            matches.append(match)
            comparisons.append(dict(sample_id=sample_id, source_sha256=record["source_sha256"], coordinate=coordinate,
                                    expected=count, observed=observed[coordinate], match=int(match)))
        program_match.append(all(matches))
    save_csv(OUT / "comparisons.csv", comparisons)
    save_csv(OUT / "skipped.csv", skipped, ["sample_id", "reason"])
    per_coordinate = []
    for coordinate in protocol["coordinates"]:
        values = [r["match"] for r in comparisons if r["coordinate"] == coordinate]
        low, high = wilson(sum(values), len(values))
        per_coordinate.append(dict(coordinate=coordinate, programs=len(values), matches=sum(values),
                                   agreement=sum(values)/len(values) if values else None,
                                   wilson95_low=low, wilson95_high=high))
    save_csv(OUT / "per_coordinate.csv", per_coordinate)
    usage = resource.getrusage(resource.RUSAGE_SELF)
    save_json(OUT / "summary.json", dict(extractor=VERSION, selected=len(selected), evaluated_programs=len(program_match),
              skipped=len(skipped), comparisons=len(comparisons), matches=sum(r["match"] for r in comparisons),
              mismatches_by_coordinate=dict(Counter(r["coordinate"] for r in comparisons if not r["match"])),
              checked_coordinate_count=len(protocol["coordinates"]), exact_checked_coordinate_vector_matches=sum(program_match),
              vector_agreement=sum(program_match)/len(program_match) if program_match else None,
              vector_wilson95=wilson(sum(program_match), len(program_match)),
              warning="Existing-cohort exploratory count validation; Wilson intervals assume independent programs and do not account for shared tasks. No span or full-registry validation claimed.",
              start_utc=started_utc, end_utc=datetime.now(timezone.utc).isoformat(), wall_seconds=time.monotonic()-start,
              parent_cpu_seconds=usage.ru_utime+usage.ru_stime, parent_peak_rss_kib=usage.ru_maxrss,
              child_resource_attribution="not measured separately; do not interpret parent RSS as combined peak", gpu_hours=0,
              processed_examples=len(selected), generated_tokens=0, protocol_sha256=expected))
    outputs = {p.name: digest(p) for p in OUT.iterdir() if p.is_file() and p.name not in {"run.lock", "complete.json"}}
    save_json(marker, dict(status="Completed", protocol_sha256=expected, source_digests=input_digests,
                           outputs=outputs, pbs_job_id=os.getenv("PBS_JOBID")))
    LOG.info("evaluated=%d matches=%d/%d RUN_STATUS=SUCCESS", len(program_match), sum(r["match"] for r in comparisons), len(comparisons))


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        LOG.exception("RUN_STATUS=FAILED")
        raise
