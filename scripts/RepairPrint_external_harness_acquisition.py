"""Cache-first external harness acquisition; no bug evaluation or tuning."""
from datetime import datetime, timezone
import fcntl
import json
import logging
import os
from pathlib import Path
import shutil
import time

from master_benchmark_metadata import checked, checksums
from master_research_audit import digest, save_json

ROOT = Path(__file__).resolve().parents[1]
REPOSITORIES = {
    'Defects4J_harness': 'https://github.com/rjust/defects4j.git',
    'BugsInPy_harness': 'https://github.com/soarsmu/BugsInPy.git',
}


def main():
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(name)s %(message)s')
    output = ROOT / 'results/master_20261221/10_real_world_validation/harness_acquisition'
    output.mkdir(parents=True, exist_ok=True)
    lock = (output / 'run.lock').open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    scratch = os.getenv('TMPDIR')
    if not scratch or not Path(scratch).is_dir():
        raise RuntimeError('Validated job-local cache required')
    cache = Path(scratch) / 'RepairPrint_external_harnesses'
    cache.mkdir(exist_ok=True)
    receipts = []
    for name, url in REPOSITORIES.items():
        marker = output / f'{name}.json'
        destination = ROOT / 'content/datasets' / name
        if marker.exists():
            old = json.loads(marker.read_text())
            if old['status'] != 'Completed' or checksums(destination) != old['checksums']:
                raise RuntimeError('Changed completed harness acquisition')
            receipts.append(old)
            continue
        started = time.monotonic()
        cached = cache / name
        if not cached.exists():
            temporary = cache / f'{name}.{os.getpid()}.part'
            checked(['git', 'clone', '--depth', '1', '--no-recurse-submodules', url, str(temporary)], ROOT)
            checked(['git', 'fsck', '--no-dangling'], temporary)
            os.replace(temporary, cached)
        revision = checked(['git', 'rev-parse', 'HEAD'], cached)
        hashes = checksums(cached)
        if not hashes:
            raise RuntimeError('Empty acquisition')
        if destination.exists():
            if checksums(destination) != hashes:
                raise RuntimeError('Refusing to overwrite existing corpus')
        else:
            temporary = destination.with_name(destination.name + f'.{os.getpid()}.part')
            shutil.copytree(cached, temporary)
            if checksums(temporary) != hashes:
                raise RuntimeError('Cache/project-copy mismatch')
            os.replace(temporary, destination)
        receipt = dict(status='Completed', repository=url, revision=revision, checksums=hashes,
            project_path=str(destination), cached_path=str(cached), implementation_sha256=digest(__file__),
            completed_utc=datetime.now(timezone.utc).isoformat(), wall_seconds=time.monotonic() - started,
            scope='Top-level benchmark harness/manifests and tracked files; historical project repositories, initialization dependencies and validated bug executions remain pending',
            external_holdout='No model evaluation, label remapping, prompt selection or feature tuning on external bugs performed by this acquisition',
            licensing='Do not redistribute historical source/test material before per-project license review',
            pbs_job_id=os.getenv('PBS_JOBID'))
        save_json(marker, receipt)
        receipts.append(receipt)
    save_json(output / 'complete.json', dict(status='Completed', repositories=len(receipts),
              revisions={name: r['revision'] for name, r in zip(REPOSITORIES, receipts)},
              scope='Harness acquisition only; not completed real-world validation'))


if __name__ == '__main__':
    main()
