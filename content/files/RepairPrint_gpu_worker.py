"""Persistent project GPU worker: task completion never releases the allocation."""
import fcntl
import json
import logging
import os
from pathlib import Path
import platform
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from master_research_audit import save_json, digest
from RepairPrint_decoder_pilot import reserve_device

BASE=ROOT/"artifacts/gpu_pool"
LOG=logging.getLogger("RepairPrint_persistent_gpu")
STOP=False
CHILD=None
WORKER_SOURCE_SHA256=digest(__file__)


def health_tick(job,successor,uuid):
    """Per-job CUDA challenge receipt; never infer freshness from node clocks."""
    import torch
    challenge=BASE/'handoff_challenge.json'
    try:value=json.loads(challenge.read_text()) if challenge.exists() else {}
    except (ValueError,OSError):
        LOG.warning('Invalid handoff challenge; retain allocation and await a fresh challenge')
        return
    if not isinstance(value,dict):return
    nonce=value.get('nonce') if value.get('candidate_job_id')==job else None
    try:
        passed=torch.ones(1,device='cuda:0').sum().item()==1
    except Exception:
        passed=False
    (BASE/'health').mkdir(exist_ok=True)
    save_json(BASE/'health'/f'{job}.json',dict(status='Completed' if passed else 'Failed',job_id=job,
        successor=successor,device_uuid=uuid,cuda_test=passed,challenge_nonce=nonce,
        host=platform.node(),source_sha256=WORKER_SOURCE_SHA256))


def interrupted(signum, frame):
    global STOP
    STOP=True
    if CHILD is not None and CHILD.poll() is None:
        os.killpg(CHILD.pid,signal.SIGTERM)


def registry_update(value):
    with (BASE/"registry.lock").open("a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        path=BASE/"registry.json"
        try:record=json.loads(path.read_text()) if path.exists() else {}
        except ValueError:
            LOG.error('Invalid registry JSON; retaining worker and rebuilding administrative state')
            record=dict(job_id=os.getenv('PBS_JOBID'),host=platform.node())
        if not isinstance(record,dict):record=dict(job_id=os.getenv('PBS_JOBID'),host=platform.node())
        record.update(value)
        save_json(path,record)


def main():
    global CHILD
    for name in ("pending","done","failed","locks"):(BASE/name).mkdir(parents=True,exist_ok=True)
    logs=ROOT/"logs/master_20261221";logs.mkdir(parents=True,exist_ok=True)
    logging.basicConfig(level=logging.INFO,format="%(asctime)s %(levelname)s %(name)s pid=%(process)d %(message)s",
        handlers=[logging.StreamHandler(sys.stdout),logging.FileHandler(logs/f"persistent_gpu_{os.getenv('PBS_JOBID','local')}.log")])
    job=os.environ["PBS_JOBID"]
    signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)
    # Reserve continuation immediately; it has no allocated GPU while held.
    result=subprocess.run(["qsub","-W",f"depend=afterany:{job}","-o",str(logs/f"worker_successor_{job}.out"),
        "-e",str(logs/f"worker_successor_{job}.err"),str(ROOT/"run_on_astra/RepairPrint_gpu_worker.pbs")],capture_output=True,text=True,check=True)
    successor=result.stdout.strip()
    (BASE/'workers').mkdir(exist_ok=True)
    save_json(BASE/'workers'/f'{job}.json',dict(job_id=job,successor=successor,phase='initializing'))
    registry_update(dict(job_id=job,successor=successor,phase="initializing",host=platform.node(),started_utc=datetime.now(timezone.utc).isoformat()))
    LOG.info("Persistent worker job=%s successor=%s python=%s cwd=%s",job,successor,sys.executable,ROOT)
    uuid,device_lock=reserve_device()
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:raise RuntimeError("Allocated one-device CUDA check failed")
    check=torch.ones(1,device="cuda:0").sum().item()
    if check!=1:raise RuntimeError("CUDA health check failed")
    torch.cuda.empty_cache()
    registry_update(dict(phase="idle",device_uuid=uuid,cuda_test=True,torch=torch.__version__,torch_cuda=torch.version.cuda))
    health_tick(job,successor,uuid)
    started=time.monotonic()
    while not STOP:
        completion=ROOT/"artifacts/project.complete.json"
        intentional=ROOT/"artifacts/gpu_reservations.stop"
        # Only whole-project completion or explicit pool stop closes a healthy worker.
        try:project_done=completion.exists() and json.loads(completion.read_text()).get('status')=='Completed'
        except (ValueError,OSError,AttributeError):project_done=False
        if completion.exists() and not project_done:LOG.error('Ignoring invalid whole-project marker; GPU retained')
        if project_done or intentional.exists():
            subprocess.run(["qdel",successor],capture_output=True)
            registry_update(dict(phase="stopped",reason="whole_project_complete" if project_done else "explicit_pool_stop"))
            LOG.info("RUN_STATUS=STOPPED whole-project completion or explicit stop");return
        if time.monotonic()-started>94*3600:
            registry_update(dict(phase="renewing",reason="near_walltime"))
            LOG.info("RUN_STATUS=CONTINUED successor=%s",successor);return
        registry_update(dict(heartbeat_utc=datetime.now(timezone.utc).isoformat(),phase="idle",task_id=None))
        health_tick(job,successor,uuid)
        executed=False
        for descriptor in sorted((BASE/"pending").glob("*.json")):
            task_id=descriptor.stem
            if (BASE/"done"/descriptor.name).exists() or (BASE/"failed"/descriptor.name).exists():continue
            with (BASE/"locks"/f"{task_id}.lock").open("a+") as lock:
                try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:continue
                try:
                    spec=json.loads(descriptor.read_text())
                    if not isinstance(spec,dict):raise ValueError('Task must be a JSON object')
                    dependencies=spec.get('depends_on',[])
                    if not isinstance(dependencies,list) or not all(isinstance(p,str) for p in dependencies):raise ValueError('Invalid dependencies')
                    allowed=spec.get('allowed_job_ids',[])
                    if not isinstance(allowed,list) or not all(isinstance(p,str) for p in allowed):raise ValueError('Invalid worker allowlist')
                    if 'cwd' in spec and not isinstance(spec['cwd'],str):raise ValueError('Invalid working directory')
                except (ValueError,OSError) as exc:
                    save_json(BASE/'failed'/descriptor.name,dict(status='Failed',reason=repr(exc),scope='Malformed task; GPU retained'))
                    continue
                if spec.get('allowed_job_ids') and job not in spec['allowed_job_ids']:continue
                dependencies=[Path(p) for p in dependencies]
                if any(not p.is_file() for p in dependencies):continue
                argv=spec.get("argv")
                if not isinstance(argv,list) or not argv or not all(isinstance(x,str) for x in argv):
                    save_json(BASE/"failed"/descriptor.name,dict(status="Failed",reason="invalid argv"));continue
                env=os.environ.copy();env["CUDA_VISIBLE_DEVICES"]=uuid;env["REPAIRPRINT_GPU_LEASE_JOB"]=job
                tick=time.monotonic()
                registry_update(dict(phase="busy",task_id=task_id))
                LOG.info("Task starting id=%s argv=%s",task_id,argv)
                try:CHILD=subprocess.Popen(argv,cwd=spec.get("cwd",str(ROOT)),env=env,start_new_session=True)
                except (OSError,ValueError) as exc:
                    save_json(BASE/'failed'/descriptor.name,dict(status='Failed',reason=repr(exc),scope='Child launch failed; GPU retained'))
                    continue
                while CHILD.poll() is None:
                    if time.monotonic()-started>94*3600 and not STOP:
                        LOG.info('Checkpoint current task for prequeued wall-time continuation')
                        interrupted(signal.SIGTERM,None)
                    registry_update(dict(phase="busy",task_id=task_id,heartbeat_utc=datetime.now(timezone.utc).isoformat()))
                    health_tick(job,successor,uuid)
                    time.sleep(5)
                code=CHILD.returncode;CHILD=None
                if STOP:
                    LOG.info("Task interrupted; leave descriptor available for successor");break
                marker=None;valid=False
                try:
                    marker=Path(spec['completion_marker'].format(job_id=job)) if spec.get('completion_marker') else None
                    valid=code==0 and marker is not None and marker.is_file()
                    if valid:valid=json.loads(marker.read_text()).get('status')=='Completed'
                except (ValueError,KeyError,AttributeError,OSError):
                    LOG.exception('Invalid task completion marker; task fails, GPU retained')
                record=dict(task_id=task_id,status="Completed" if valid else "Failed",exit_code=code,pbs_job_id=job,
                    elapsed_seconds=time.monotonic()-tick,completed_utc=datetime.now(timezone.utc).isoformat(),
                    marker=str(marker) if marker else None,marker_sha256=digest(marker) if valid else None)
                save_json(BASE/("done" if valid else "failed")/descriptor.name,record)
                LOG.info("Task ended id=%s status=%s; GPU remains reserved",task_id,record["status"])
                executed=True
                break
        if not executed:time.sleep(5)
    registry_update(dict(phase="interrupted",successor=successor))
    LOG.info("RUN_STATUS=INTERRUPTED successor retained=%s",successor)
    raise SystemExit(143)


if __name__=="__main__":
    try:main()
    except BaseException:
        LOG.exception("Worker exiting; investigate application/hardware status")
        raise
