"""Refresh only numerically valid paired analyses as completed fits arrive."""
import fcntl
import hashlib
import json
import logging
import os
from pathlib import Path
import signal
import subprocess
import time

from master_research_audit import save_json, digest

ROOT = Path(__file__).resolve().parents[1]
STOP = False


def stop(signum, frame):
    global STOP
    STOP = True


def main():
    state = ROOT / 'artifacts/statistics_reconciler'
    state.mkdir(parents=True, exist_ok=True)
    lock = (state / 'run.lock').open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    logging.basicConfig(level=logging.INFO)
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    started = time.monotonic()
    while not STOP and time.monotonic() - started < 94 * 3600:
        if (ROOT / 'artifacts/gpu_reservations.stop').exists() or (ROOT / 'artifacts/project.complete.json').exists():
            return
        paths = sorted((ROOT / 'results/master_20261221/05_classification').rglob('complete.json'))
        fingerprint = hashlib.sha256(digest(ROOT/'scripts/RepairPrint_controlled_statistics_v3.py').encode()+b''.join(str(p.relative_to(ROOT)).encode() + p.read_bytes() for p in paths)).hexdigest()
        marker = state / 'last_snapshot.json'
        previous = json.loads(marker.read_text()) if marker.exists() else {}
        if previous.get('fingerprint') != fingerprint:
            result = subprocess.run([str(ROOT / '.venv/bin/python'), str(ROOT / 'scripts/RepairPrint_controlled_statistics_v3.py')], cwd=ROOT)
            if result.returncode == 0:
                save_json(marker, dict(status='Completed', fingerprint=fingerprint, pbs_job_id=os.getenv('PBS_JOBID')))
            else:
                logging.error('Statistical refresh failed exit=%s; retry after wait, GPU untouched', result.returncode)
        for _ in range(300):
            if STOP:
                break
            time.sleep(1)
    raise SystemExit(143)


if __name__ == '__main__':
    main()
