"""Two-hour acquire-before-release handoff over the existing inbox worker.

Never retire a queued/unhealthy replacement, a busy old worker, or a stale park
acknowledgement. The existing three-allocation global ceiling is respected.
"""
import fcntl
import json
from pathlib import Path
import subprocess
import time
import uuid

from master_research_audit import save_json

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'artifacts/gpu_pool'
STATE=BASE/'handoff_controller.json'
FIRST=True


def elapsed(job):
    parts=str(job.get('resources_used',{}).get('walltime','0:0:0')).split(':')
    return sum(int(value)*factor for value,factor in zip(reversed(parts),[1,60,3600]))


def retirement_gate(old_id,new_id,old,new,health,park,nonce):
    return bool(old_id!=new_id and old.get('job_state')=='R' and new.get('job_state')=='R'
        and old.get('exec_vnode') and new.get('exec_vnode')
        and int(new.get('Resource_List',{}).get('ngpus',0))>=1
        and health.get('job_id')==new_id and health.get('cuda_test') is True
        and health.get('status')=='Completed' and health.get('challenge_nonce')==nonce
        and park.get('job_id')==old_id and park.get('phase')=='parked'
        and park.get('challenge_nonce')==nonce and bool(nonce)
        and health.get('device_uuid') and park.get('device_uuid')
        and health['device_uuid']!=park['device_uuid'])


def read(path):
    return json.loads(path.read_text()) if path.exists() else {}


def owned_gpu(job):
    return job.get('Job_Name','').startswith('RepairPrint') and job.get('queue')=='gpuq'


def delete_owned(job_id,jobs):
    if not job_id or job_id not in jobs:return
    if not owned_gpu(jobs[job_id]):raise RuntimeError('Refuse to cancel an unrelated allocation')
    subprocess.run(['qdel',job_id],check=True,capture_output=True,text=True,timeout=30)


def restore(record):
    with (BASE/'registry.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        current=read(BASE/'registry.json');current.update(record);save_json(BASE/'registry.json',current)


def step(jobs):
    global FIRST
    state=read(STATE)
    if not state:
        state=dict(phase='Monitoring; busy workers and global allocation ceiling are preserved',pending=None,interval_seconds=7200)
        save_json(STATE,state)
    pending=state.get('pending')
    if not pending:
        active=read(BASE/'registry.json');old_id=active.get('job_id');old=jobs.get(old_id,{})
        if not owned_gpu(old) or old.get('job_state')!='R' or elapsed(old)<7200:return
        if active.get('phase')!='idle':return
        # Two ordinary shared allocations plus a temporary third are authorized.
        # The explicit retention of a third RepairPrint allocation does not authorize a fourth.
        allocated=sum(j.get('queue')=='gpuq' and j.get('job_state') in ['R','E','B'] for j in jobs.values())
        if allocated>=3:
            save_json(STATE,dict(phase='Deferred at global allocation ceiling',pending=None,interval_seconds=7200))
            return
        if time.time()<state.get('retry_after',0):return
        if any(j.get('Job_Name')=='RepairPrint_handoff' and j.get('job_state') in ['Q','R','H','B','E'] for j in jobs.values()):return
        identifier=uuid.uuid4().hex
        folder=BASE/'handoffs'/identifier;folder.mkdir(parents=True,exist_ok=True)
        submitted=subprocess.run(['qsub','-N','RepairPrint_handoff','-o',str(ROOT/f'logs/master_20261221/handoff_{identifier}.out'),
            '-e',str(ROOT/f'logs/master_20261221/handoff_{identifier}.err'),str(ROOT/'run_on_astra/RepairPrint_gpu_worker.pbs')],
            check=True,capture_output=True,text=True,timeout=30).stdout.strip()
        pending=dict(id=identifier,old_job=old_id,new_job=submitted,old_snapshot=active,phase='queued')
        save_json(STATE,dict(phase='Waiting for allocated healthy replacement',pending=pending,interval_seconds=7200))
        FIRST=False;return
    old_id,new_id=pending['old_job'],pending['new_job']
    old,new=jobs.get(old_id,{}),jobs.get(new_id,{})
    if pending.get('phase')=='retiring':
        if old.get('job_state') in ['R','E','B']:return
        health=read(BASE/'health'/f'{new_id}.json')
        if new.get('job_state')!='R' or not health.get('cuda_test'):raise RuntimeError('Replacement not running during retirement reconciliation')
        restore(dict(job_id=new_id,successor=health['successor'],device_uuid=health['device_uuid'],host=health['host'],cuda_test=True))
        save_json(BASE/'handoffs'/pending['id']/'complete.json',dict(status='Completed',old_job=old_id,new_job=new_id,
            gate='Replacement allocated/CUDA-healthy before old parked worker retired',nonce=pending['nonce']))
        save_json(STATE,dict(phase='Completed handoff',pending=None,interval_seconds=7200));FIRST=False;return
    if not new:
        successor=read(BASE/'workers'/f'{new_id}.json').get('successor')
        if successor in jobs and owned_gpu(jobs[successor]):
            pending.update(new_job=successor,phase='queued',missing_checks=0)
            save_json(STATE,dict(phase='Recovering candidate through its prequeued successor',pending=pending,interval_seconds=7200))
            return
        # PBS might briefly omit a just-submitted job: never delete the old worker.
        pending['missing_checks']=pending.get('missing_checks',0)+1
        if pending['missing_checks']>=3:
            snapshot=pending['old_snapshot']
            if old.get('job_state')=='R':
                restore({key:snapshot[key] for key in ['job_id','successor','device_uuid','host'] if key in snapshot})
            save_json(BASE/'handoff_challenge.json',dict(handoff_id=pending['id'],cancel=True))
            save_json(BASE/'handoffs'/pending['id']/'failed.json',dict(status='Failed',reason='Candidate unavailable; original allocation retained'))
            save_json(STATE,dict(phase='Candidate failed; old reservation preserved',pending=None,retry_after=time.time()+7200,interval_seconds=7200))
        else:save_json(STATE,dict(phase='Checking omitted candidate; no retirement',pending=pending,interval_seconds=7200))
        return
    if new.get('job_state') in ['Q','H','B']:return
    if new.get('job_state')!='R':return
    health=read(BASE/'health'/f'{new_id}.json')
    if not health.get('cuda_test'):return
    if old.get('job_state')!='R':
        successor=pending['old_snapshot'].get('successor')
        successor_health=read(BASE/'health'/f'{successor}.json') if successor else {}
        if jobs.get(successor,{}).get('job_state')=='R' and owned_gpu(jobs[successor]) and successor_health.get('cuda_test'):
            pending.update(old_job=successor,old_snapshot=dict(job_id=successor,successor=successor_health['successor'],
                device_uuid=successor_health['device_uuid'],host=successor_health['host']))
            pending.pop('park_task',None);pending.pop('nonce',None)
            save_json(STATE,dict(phase='Continuing across ordinary PBS renewal',pending=pending,interval_seconds=7200))
            return
        if old.get('job_state') in ['E','B']:return
        # The old PBS allocation ended on its own. An actually running healthy
        # replacement can take ownership; only an unused owned successor is canceled.
        if successor in jobs and jobs[successor].get('job_state') in ['Q','H']:
            delete_owned(successor,jobs)
        restore(dict(job_id=new_id,successor=health['successor'],device_uuid=health['device_uuid'],host=health['host'],cuda_test=True))
        save_json(BASE/'handoffs'/pending['id']/'complete.json',dict(status='Completed',old_job=old_id,new_job=new_id,
            gate='Healthy replacement adopted after old PBS allocation ended; no busy allocation deleted'))
        save_json(STATE,dict(phase='Adopted healthy replacement across PBS renewal',pending=None,interval_seconds=7200))
        return
    park_id=pending.get('park_task')
    if not park_id or (BASE/'done'/f'{park_id}.json').exists() or (BASE/'failed'/f'{park_id}.json').exists():
        park_id='000_handoff_'+uuid.uuid4().hex
        pending['park_task']=park_id
        folder=BASE/'handoffs'/pending['id']
        save_json(BASE/'pending'/f'{park_id}.json',dict(allowed_job_ids=[old_id],
            argv=['/home/swaminathanj/research_artifacts/NameSem/env/bin/python',str(ROOT/'scripts/RepairPrint_idle_handoff.py'),
                  '--old-job',old_id,'--handoff',pending['id'],'--park',park_id],cwd=str(ROOT),depends_on=[],
            completion_marker=str(folder/f'{park_id}.complete.json')))
    # Every controller restart/long pause gets a fresh challenge, never remote timestamps.
    now=time.monotonic()
    if FIRST or 'nonce' not in pending or now-pending.get('issued_monotonic',now)>120:
        pending.update(nonce=uuid.uuid4().hex,issued_monotonic=now)
        save_json(BASE/'handoff_challenge.json',dict(nonce=pending['nonce'],handoff_id=pending['id'],candidate_job_id=new_id))
        save_json(STATE,dict(phase='Fresh idle/CUDA challenge',pending=pending,interval_seconds=7200));FIRST=False;return
    park=read(BASE/'handoffs'/pending['id']/f'{park_id}.json')
    if retirement_gate(old_id,new_id,old,new,health,park,pending['nonce']):
        lock=(BASE/'locks'/f'{park_id}.lock').open('a+')
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            pass # Old parent still owns its blocking parked task.
        else:
            lock.close();return
        lock.close()
        pending['phase']='retiring'
        save_json(BASE/'handoffs'/pending['id']/'gate.json',dict(old_job=old_id,new_job=new_id,health=health,park=park,nonce=pending['nonce']))
        save_json(STATE,dict(phase='Retiring verified parked worker',pending=pending,interval_seconds=7200))
        try:
            delete_owned(pending['old_snapshot'].get('successor'),jobs)
            delete_owned(old_id,jobs)
        except Exception:
            pending['phase']='queued'
            pending.pop('nonce',None)
            save_json(STATE,dict(phase='Retry fresh handoff gate after scheduler error; old reservation preserved',pending=pending,interval_seconds=7200))
            raise
        return
    # Keep leases fresh while a formerly idle worker finishes new work.
    pending.update(nonce=uuid.uuid4().hex,issued_monotonic=now)
    save_json(BASE/'handoff_challenge.json',dict(nonce=pending['nonce'],handoff_id=pending['id'],candidate_job_id=new_id))
    save_json(STATE,dict(phase='Waiting for live parked acknowledgement',pending=pending,interval_seconds=7200))
