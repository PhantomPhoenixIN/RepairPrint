"""Acquire public benchmark metadata cache-first; do not analyze bug outcomes."""
from datetime import datetime, timezone
import hashlib
import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
import time

from master_research_audit import digest, save_json

ROOT = Path(__file__).resolve().parents[1]
LOG = logging.getLogger("RepairPrint_metadata")
REPOSITORIES = {
    "ManyBugs_metadata": "https://github.com/squaresLab/ManyBugs.git",
    "BugsJar_metadata": "https://github.com/bugs-dot-jar/bugs-dot-jar.git",
}


def checked(argv, cwd):
    LOG.info("argv=%s cwd=%s", argv, cwd)
    result = subprocess.run(argv, cwd=cwd, capture_output=True, text=True, timeout=300)
    LOG.info("exit=%d stdout=%s stderr=%s", result.returncode, result.stdout[:2000], result.stderr[:2000])
    result.check_returncode()
    return result.stdout.strip()


def checksums(folder):
    return {str(p.relative_to(folder)): digest(p) for p in sorted(folder.rglob("*"))
            if p.is_file() and ".git" not in p.relative_to(folder).parts}


def main():
    logdir = ROOT / "logs/master_20261221"
    logdir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s pid=%(process)d %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(logdir / "metadata_acquisition.log")])
    scratch = os.getenv("TMPDIR")
    if not scratch or not Path(scratch).is_dir():
        raise RuntimeError("No validated job-local TMPDIR; supply a valid cache location before acquisition")
    cache = Path(scratch) / "RepairPrint_metadata_20261221"
    cache.mkdir(exist_ok=True)
    manifest_dir = ROOT / "results/master_20261221/03_data_integrity"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    for name, url in REPOSITORIES.items():
        marker = manifest_dir / f"{name}.json"
        destination = ROOT / "content/datasets" / name
        if marker.exists():
            old = json.loads(marker.read_text())
            if destination.exists() and checksums(destination) == old["checksums"]:
                LOG.info("Validated completed acquisition %s; skipping", name)
                continue
            raise RuntimeError("Existing metadata differs; preserve and investigate")
        started = time.monotonic()
        cached = cache / name
        if not cached.exists():
            partial = cache / f"{name}.{os.getpid()}.part"
            checked(["git", "clone", "--depth", "1", "--no-recurse-submodules", url, str(partial)], ROOT)
            os.replace(partial, cached)
        commit = checked(["git", "rev-parse", "HEAD"], cached)
        checked(["git", "fsck", "--no-dangling"], cached)
        hashes = checksums(cached)
        if not hashes:
            raise RuntimeError("Downloaded repository contains no checked-out metadata")
        if destination.exists():
            if checksums(destination) != hashes:
                raise RuntimeError("Refusing to replace existing metadata directory")
        else:
            destination.parent.mkdir(parents=True, exist_ok=True)
            partial_destination = destination.with_name(destination.name + f".{os.getpid()}.part")
            shutil.copytree(cached, partial_destination)
            if checksums(partial_destination) != hashes:
                raise RuntimeError("Project copy does not match cache")
            os.replace(partial_destination, destination)
        save_json(marker, dict(status="Completed", scope="Top-level benchmark metadata only; submodules, scenario source archives and tests NOT acquired or executed",
            repository=url, revision=commit, checksums=hashes, cached_path=str(cached), project_path=str(destination),
            completed_utc=datetime.now(timezone.utc).isoformat(), pbs_job_id=os.getenv("PBS_JOBID"), wall_seconds=time.monotonic()-started,
            license_status="Project/source licenses require separate per-component review; acquisition is not redistribution permission",
            outcome_access="No bug source, labels or tests analyzed for external model selection"))
    LOG.info("RUN_STATUS=SUCCESS scope=metadata_acquisition_only")


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        LOG.exception("RUN_STATUS=FAILED")
        raise
