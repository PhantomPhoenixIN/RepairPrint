"""Detached completion monitor and authorized Git checkpoint for one GPU study."""
import fcntl
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime, timezone

from master_research_audit import digest, save_json

ROOT = Path(__file__).resolve().parents[1]
LOG = logging.getLogger("RepairPrint_embedding_reconciler")
MARKER = ROOT / "cache/embeddings/master_20261221/qwen_decoder_512/complete.json"
STATE = ROOT / "artifacts/master_embedding_publication.json"


def run(argv):
    LOG.info("argv=%s", argv)
    result = subprocess.run(argv,cwd=ROOT,capture_output=True,text=True,timeout=300)
    LOG.info("exit=%s stdout=%s stderr=%s",result.returncode,result.stdout[-2000:],result.stderr[-2000:])
    result.check_returncode()
    return result.stdout


def main():
    logs=ROOT/"logs/master_20261221";logs.mkdir(parents=True,exist_ok=True)
    logging.basicConfig(level=logging.INFO,format="%(asctime)s %(levelname)s %(name)s pid=%(process)d %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout),logging.FileHandler(logs/"embedding_reconciler.log")])
    lock=(ROOT/"artifacts/master_embedding_reconciler.lock").open("a+")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    started=time.monotonic();last_log=0
    while True:
        if STATE.exists() and json.loads(STATE.read_text()).get("status")=="Completed":
            LOG.info("Validated recorded publication; RUN_STATUS=SUCCESS");return
        if MARKER.exists():
            receipt=json.loads(MARKER.read_text())
            if receipt.get("status")!="Completed" or receipt.get("rows")!=256273:
                raise RuntimeError("Embedding completion population/status mismatch")
            for shard in receipt["shard_manifests"]:
                if not (ROOT/shard["path"]).is_file() or digest(ROOT/shard["path"])!=shard["sha256"]:
                    raise RuntimeError("Completed embedding shard failed checksum validation")
            save_json(STATE,dict(status="Running",phase="validated_source_embeddings",marker_sha256=digest(MARKER),checked_utc=datetime.now(timezone.utc).isoformat()))
            run([str(ROOT/".venv/bin/python"),str(ROOT/"scripts/master_export_artifacts.py")])
            # Store only derived, bounded publication metadata; large source embeddings
            # remain in the project cache with released hashes/acquisition provenance.
            if run(["git","branch","--show-current"]).strip() != "research/journal-audit-20261221":
                raise RuntimeError("Active branch changed; preserve user checkout and stop publication")
            paths=["reproducibility/audit_20261221","experiment_registry.csv","experiment_completion_matrix.csv"]
            run(["git","add",*paths])
            changes=subprocess.run(["git","diff","--cached","--quiet","--",*paths],cwd=ROOT)
            if changes.returncode==1:
                run(["git","commit","--only","-m","Record completed frozen decoder embeddings and measured resource use","--",*paths])
            elif changes.returncode!=0:
                raise RuntimeError("Cannot inspect staged publication changes")
            run(["git","push","origin","research/journal-audit-20261221"])
            commit=run(["git","rev-parse","HEAD"]).strip()
            save_json(STATE,dict(status="Completed",commit=commit,marker_sha256=digest(MARKER),completed_utc=datetime.now(timezone.utc).isoformat(),pbs_job_id=os.getenv("PBS_JOBID")))
            LOG.info("RUN_STATUS=SUCCESS commit=%s",commit);return
        active=[]
        identifiers={"93165.hn01"}
        for path in (ROOT/"artifacts").glob("master_embeddings_successor_*.txt"):
            identifiers.add(path.read_text().strip())
        for job in sorted(identifiers):
            result=subprocess.run(["qstat","-f","-F","json",job],capture_output=True,text=True,timeout=30)
            if result.returncode==0:
                for info in json.loads(result.stdout).get("Jobs",{}).values():
                    if info.get("job_state") in ("Q","R","H","E","W"):active.append(job)
        if not active:
            raise RuntimeError("No live GPU attempt/successor and no validated completion; inspect GPU code logs instead of retrying a code failure forever")
        if time.monotonic()-last_log>=60:
            LOG.info("Waiting for validated marker; GPU chain=%s",active);last_log=time.monotonic()
        if time.monotonic()-started>94*3600:
            LOG.info("CPU controller continuation required");raise SystemExit(143)
        time.sleep(30)


if __name__=="__main__":
    try:main()
    except BaseException:
        LOG.exception("RUN_STATUS=INTERRUPTED_OR_FAILED")
        raise
