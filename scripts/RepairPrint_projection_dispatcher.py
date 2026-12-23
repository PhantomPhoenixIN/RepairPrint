"""Resume the frozen projected comparison matrix with a pilot acceptance gate."""
import fcntl,json,logging,os,signal,subprocess,time
from datetime import datetime,timezone
from pathlib import Path
from RepairPrint_projection_matrix import ROOT,OUT,task_directory,task_identity
from master_research_audit import digest,save_json

BASE=ROOT/'artifacts/projected_dispatcher'
STOP=False
LEARNERS=['logistic','linear_svm','forest','hist_gb','mlp']

def stop(*_):
    global STOP
    STOP=True

def plans(pilot):
    for cohort in (['public'] if pilot else ['public','codenet']):
        for representation in (['repairprint'] if pilot else ['repairprint','token_tfidf','char_tfidf','raw_ast','qwen']):
            for learner in LEARNERS:
                yield dict(cohort=cohort,representation=representation,learner=learner,
                    dimensions='70' if pilot or learner!='logistic' else '10,20,30,45,60,70',
                    seeds='42' if pilot else '42,123,2026,3407,7777',hold_language='all',train_fraction=1.0,pilot=pilot)
            if not pilot:
                for language in ['python','java','c','cpp']:
                    yield dict(cohort=cohort,representation=representation,learner='logistic',dimensions='70',
                        seeds='42,123,2026,3407,7777',hold_language=language,train_fraction=1.0,pilot=False)

def done(args):
    folder=task_directory(args)
    excluded=folder/'excluded.json'
    if excluded.exists():
        receipt=json.loads(excluded.read_text())
        if receipt.get('configuration')!=task_identity(args):raise RuntimeError('Exclusion configuration mismatch')
        return receipt.get('status')=='Not applicable'
    path=folder/'complete.json'
    if not path.exists():return False
    receipt=json.loads(path.read_text())
    if receipt.get('status')!='Completed' or receipt.get('configuration')!=task_identity(args):
        raise RuntimeError(f'Invalid completion: {path}')
    fits=list(folder.glob('*/d*/init*/complete.json'))
    expected=len(args['seeds'].split(','))*len(args['dimensions'].split(','))*(3 if args['learner'] in ['forest','mlp'] else 1)
    if len(fits)!=expected or receipt['fits']!=expected:raise RuntimeError('Completed fit count mismatch')
    for fit in fits:
        saved=json.loads(fit.read_text())
        if saved['configuration']!=task_identity(args) or digest(fit.parent/'predictions.parquet')!=saved['prediction_sha256']:
            raise RuntimeError(f'Invalid prediction receipt: {fit}')
    return True

def queue():
    result=subprocess.run(['qstat','-f','-F','json'],check=True,capture_output=True,text=True,timeout=60)
    return json.loads(result.stdout).get('Jobs',{})

def step():
    pilots=list(plans(True));pilot_ok=all(done(args) for args in pilots)
    resume=OUT/'resume_check.complete.json'
    if pilot_ok and not resume.exists():raise RuntimeError('Pilot lacks checkpoint continuity receipt')
    if pilot_ok:
        saved=json.loads(resume.read_text())
        if saved.get('status')!='Completed' or saved['environment']!=task_identity({}):
            raise RuntimeError('Checkpoint continuity environment changed')
    selected=list(plans(False)) if pilot_ok else pilots
    jobs=queue()
    live={key:value for key,value in jobs.items() if value.get('job_state') in ['R','Q','H','B','E']}
    active=sum(job.get('Job_Name','').startswith('RepairPrint_projected') and job.get('job_state')!='H' for job in live.values())
    used=sum(int(job.get('Resource_List',{}).get('ncpus',0)) for job in live.values()
        if job.get('Job_Name','').startswith('RepairPrint') and job.get('queue')=='cpuq' and job.get('job_state')!='H')
    complete=0;failures=[];submitted=None
    for args in selected:
        if done(args):complete+=1;continue
        key=task_directory(args).name
        descriptor=BASE/f'{key}.task.json';receipt=BASE/f'{key}.submission.json'
        if any(job.get('Variable_List',{}).get('RP_MATRIX_TASK')==str(descriptor) for job in live.values()):continue
        if receipt.exists():
            failures.append(dict(task=key,reason='Submission chain inactive without validated completion; diagnose before retry'))
            continue
        if active>=4 or used+2>16 or submitted:continue
        arguments=[]
        for name,value in args.items():
            if name=='pilot':
                if value:arguments.append('--pilot')
            else:arguments.extend(['--'+name.replace('_','-'),str(value)])
        spec=dict(arguments=arguments,resume_check=args['pilot'] and args['learner']=='logistic')
        save_json(descriptor,spec)
        # Write intent before qsub; an ambiguous submission is diagnosed, never duplicated.
        save_json(receipt,dict(status='Submitting',arguments=args,created_utc=datetime.now(timezone.utc).isoformat()))
        result=subprocess.run(['qsub','-v',f'RP_MATRIX_TASK={descriptor}',
            '-o',str(ROOT/f'logs/master_20261221/projected_{key}.out'),
            '-e',str(ROOT/f'logs/master_20261221/projected_{key}.err'),
            str(ROOT/'run_on_astra/RepairPrint_projected.pbs')],check=True,capture_output=True,text=True,timeout=60)
        submitted=result.stdout.strip()
        save_json(receipt,dict(status='Submitted',job_id=submitted,arguments=args,descriptor_sha256=digest(descriptor)))
        logging.info('Submitted projected task=%s job=%s pilot=%s',key,submitted,args['pilot'])
    state=dict(status='Running',phase='Full matrix' if pilot_ok else 'Pilot',complete=complete,total=len(selected),
        failures=failures,pbs_job_id=os.getenv('PBS_JOBID'),updated_utc=datetime.now(timezone.utc).isoformat(),
        scope='Projected controls only; whole-project acceptance remains open; GPU retained')
    save_json(BASE/'status.json',state)
    if complete==len(selected) and pilot_ok:
        save_json(OUT/'matrix.complete.json',dict(state,status='Completed'))
        logging.info('RUN_STATUS=SUCCESS prepared projected matrix complete; project remains open')
        return True
    return False

def main():
    BASE.mkdir(parents=True,exist_ok=True)
    with (BASE/'controller.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s RepairPrint_projection_dispatcher %(message)s',
            handlers=[logging.StreamHandler(),logging.FileHandler(ROOT/'logs/master_20261221/projected_dispatcher.log')])
        logging.info('Startup PBS_JOBID=%s identity=%s',os.getenv('PBS_JOBID'),task_identity({}))
        signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
        started=time.monotonic()
        while not STOP and time.monotonic()-started<94*3600:
            if (ROOT/'artifacts/gpu_reservations.stop').exists():return
            if step():return
            for _ in range(30):
                if STOP:break
                time.sleep(1)
        raise SystemExit(143)

if __name__=='__main__':
    try:main()
    except BaseException:
        logging.exception('RUN_STATUS=INTERRUPTED_OR_FAILED')
        raise
