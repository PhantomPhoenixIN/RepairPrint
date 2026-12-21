"""Detached CPU dependencies for pilot grading, full grading and paired analysis.

Completion of this study does NOT stop the persistent GPU worker or mark the
whole research project complete.
"""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime,timezone
import fcntl,json,logging,os
from pathlib import Path
import sys,time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from repairprint.repair_benchmark import tasks
from repairprint.repair_score import aggregate
from repairprint.sandbox_runtime_v2 import preflight,test_program,fingerprint
from master_research_audit import digest,save_csv,save_json

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/master_20261221/07_retrieval/action_v4_v2'
CACHE=ROOT/'cache/master_20261221/retrieval_action_v4_v2'
LOG=logging.getLogger('RepairPrint_retrieval_pipeline')


def grade(job):
    task,candidate,output=job
    identity=digest(candidate);runtime=fingerprint()
    if output.exists():
        rows=pq.read_table(output).to_pylist()
        if rows and all(r['candidate_file_sha256']==identity and r['runtime']==json.dumps(runtime,sort_keys=True) for r in rows):return rows
        raise RuntimeError('Existing candidate grades have a different input/runtime')
    rows=[]
    for record in pq.read_table(candidate).to_pylist():
        source=record.pop('code')
        if record['sample_id']!=task['sample_id']:raise RuntimeError('Candidate/task mismatch')
        result=test_program(task['language'],source,task['tests'],task['setup'],task['entry_point']) if source.strip() else 'empty_output'
        rows.append(dict(record,status=result,language=task['language'],group=task['task'],candidate_file_sha256=identity,runtime=json.dumps(runtime,sort_keys=True)))
    temporary=output.with_suffix('.part');pq.write_table(pa.Table.from_pylist(rows),temporary,compression='zstd');os.replace(temporary,output)
    return rows


def paired(task_rows,arms):
    outputs=[];rng=np.random.default_rng(3407)
    lookup={(r['sample_id'],r['method']):r for r in task_rows}
    for reference in arms:
        if reference=='normalized_pair':continue
        clusters=defaultdict(list)
        for sample,method in sorted(lookup):
            if method!='normalized_pair':continue
            a=lookup[sample,method];b=lookup[sample,reference]
            clusters[a['group']].append(a['pass_at_1']-b['pass_at_1'])
        values=list(clusters.values());sizes=np.array([len(v) for v in values]);totals=np.array([sum(v) for v in values])
        draws=rng.integers(0,len(values),size=(10000,len(values)))
        distribution=totals[draws].sum(1)/sizes[draws].sum(1)
        low,high=np.quantile(distribution,[.025,.975])
        outputs.append(dict(method='normalized_pair',reference=reference,delta=float(totals.sum()/sizes.sum()),lower95=float(low),upper95=float(high),task_groups=len(values),bootstrap_draws=10000,analysis='exploratory'))
    return outputs


def score(stage):
    generation=OUT/f'{stage}_generation.complete.json';receipt=json.loads(generation.read_text())
    if receipt['status']!='Completed':raise RuntimeError('Generation status invalid')
    if stage=='pilot' and receipt['queries']!=9:raise RuntimeError('Pilot population not nine')
    preflight();mapping={r['sample_id']:r for r in tasks()}
    output=OUT/stage;output.mkdir(parents=True,exist_ok=True)
    grades=CACHE/'grades';grades.mkdir(exist_ok=True)
    jobs=[]
    for rel in receipt['paths']:
        path=ROOT/rel;ids=set(pq.read_table(path,columns=['sample_id']).column(0).to_pylist())
        if len(ids)!=1:raise RuntimeError('Mixed target identities in candidate file')
        sample=next(iter(ids));jobs.append((mapping[sample],path,grades/f'{sample.replace("/","_")}.parquet'))
    rows=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for count,result in enumerate(pool.map(grade,jobs,chunksize=1),1):
            if len(result)!=40:raise RuntimeError('Unexpected candidate budget')
            rows.extend(result)
            LOG.info('Graded stage=%s tasks=%d/%d',stage,count,len(jobs))
    protocol=json.loads((ROOT/'research_execution/20261221/07_retrieval/retrieval_action_protocol_v2.json').read_text())
    arms=protocol['arms'];all_tasks,points,_=aggregate(rows,arms,5,primary='normalized_pair')
    save_csv(output/'per_task.csv',all_tasks);save_csv(output/'summary.csv',points)
    for language in sorted({r['language'] for r in rows}):
        subset=[r for r in rows if r['language']==language]
        task_rows,stats,_=aggregate(subset,arms,5,primary='normalized_pair')
        save_csv(output/f'{language}_summary.csv',stats)
        save_csv(output/f'{language}_paired.csv',paired(task_rows,arms))
    path=output/'candidate_grades.parquet';temporary=path.with_suffix('.part')
    pq.write_table(pa.Table.from_pylist(rows),temporary,compression='zstd');os.replace(temporary,path)
    durations={};timings=OUT/f'{stage}_generation.complete.json'
    save_json(OUT/f'{stage}_scored.complete.json',dict(status='Completed',stage=stage,queries=len(jobs),candidates=len(rows),
        candidate_generation_receipt_sha256=digest(generation),grades_sha256=digest(path),
        failure_statuses={s:sum(r['status']==s for r in rows) for s in sorted({r['status'] for r in rows})},
        completed_utc=datetime.now(timezone.utc).isoformat(),pbs_job_id=os.getenv('PBS_JOBID'),
        scope='Finite-suite candidate outcomes; no full correctness or universal retrieval claim'))
    LOG.info('Validated stage=%s grading; persistent GPU remains allocated',stage)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    lock=(ROOT/'artifacts/retrieval_pipeline.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    logs=ROOT/'logs/master_20261221';logs.mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(name)s %(message)s',handlers=[logging.StreamHandler(),logging.FileHandler(logs/'retrieval_pipeline.log')])
    started=time.monotonic();last_log=0
    while True:
        for stage in ('pilot','full'):
            if (OUT/f'{stage}_generation.complete.json').exists() and not (OUT/f'{stage}_scored.complete.json').exists():score(stage)
        if (OUT/'full_scored.complete.json').exists():
            LOG.info('RUN_STATUS=SUCCESS study complete; whole-project/GPU stop markers untouched');return
        for path in (ROOT/'artifacts/gpu_pool/failed').glob('03*_retrieval_*.json'):
            raise RuntimeError(f'GPU stage failed; retained worker awaits diagnosis: {path}')
        if time.monotonic()-last_log>60:LOG.info('Waiting for preparation/GPU stage markers; no GPU release');last_log=time.monotonic()
        if time.monotonic()-started>94*3600:raise SystemExit(143)
        time.sleep(10)


if __name__=='__main__':
    try:main()
    except BaseException:LOG.exception('RUN_STATUS=INTERRUPTED_OR_FAILED');raise
