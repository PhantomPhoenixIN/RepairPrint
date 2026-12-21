"""Revalidate native repair tasks in isolation and freeze source-only prompts."""
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime,timezone
import hashlib,json,logging,os
from pathlib import Path
import sys,time

import numpy as np
import pyarrow.parquet as pq
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler,normalize
from repairprint.repair_benchmark import tasks
from repairprint.sandbox_runtime_v2 import preflight,test_program,fingerprint
from repairprint.representation_v4 import VERSION
from master_research_audit import digest,save_json,save_csv

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results/master_20261221/08_program_repair/prompt_content_v4"
CACHE=ROOT/"cache/master_20261221/prompt_content_v4"
LOG=logging.getLogger("RepairPrint_prompt_prepare")


def validate(task):
    out=OUT/"preparation"/"tasks"/f"{task['sample_id'].replace('/','_')}.json"
    identity=hashlib.sha256(json.dumps(dict(task=task,runtime=fingerprint()),sort_keys=True).encode()).hexdigest()
    if out.exists():
        saved=json.loads(out.read_text())
        if saved['task_sha256']!=identity:raise RuntimeError('Task definition changed')
        return saved
    def run(source):return test_program(task['language'],source,task['tests'],task['setup'],task['entry_point'])
    fixed=run(task['fixed']);buggy=run(task['buggy'])
    row=dict(sample_id=task['sample_id'],language=task['language'],task_sha256=identity,fixed_result=fixed,buggy_result=buggy,
             eligible=fixed=='passed' and buggy in ('test_failure','timeout','compile_failure','compile_timeout'),runtime=fingerprint())
    save_json(out,row);return row


def main():
    (OUT/'preparation/tasks').mkdir(parents=True,exist_ok=True);CACHE.mkdir(parents=True,exist_ok=True)
    logs=ROOT/'logs/master_20261221';logs.mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(name)s %(message)s',handlers=[logging.StreamHandler(),logging.FileHandler(logs/'prompt_prepare.log')])
    protocol=ROOT/'research_execution/20261221/08_program_repair/prompt_content_protocol_v1.json'
    config=json.loads(protocol.read_text())
    if digest(protocol)!=protocol.with_suffix('.sha256').read_text().split()[0]:raise RuntimeError('Protocol freeze mismatch')
    preflight();start=time.monotonic();LOG.info('START runtime=%s',fingerprint())
    source_tasks=list(tasks())
    with ProcessPoolExecutor(max_workers=4) as pool:validation=list(pool.map(validate,source_tasks,chunksize=1))
    save_csv(OUT/'preparation/eligibility.csv',validation)
    eligible={r['sample_id'] for r in validation if r['eligible']}
    records=pq.read_table(ROOT/'data/processed/public/records.parquet').to_pylist()
    by_id={r['sample_id']:r for r in records}
    vectors={r['sample_id']:r['normalized'] for r in pq.read_table(ROOT/'data/processed_v4/public/features.parquet',columns=['sample_id','normalized']).to_pylist()}
    archive=[r for r in records if r['dataset_id']=='debugbench' and r['fixed_code'] and r['buggy_code']!=r['fixed_code'] and len(r['fixed_code'])+len(r['buggy_code'])<12000]
    impute=SimpleImputer(strategy='median',keep_empty_features=True);scale=StandardScaler()
    design=normalize(scale.fit_transform(impute.fit_transform([[np.nan if v is None else v for v in vectors[r['sample_id']].values()] for r in archive])))
    queries=[]
    for task in source_tasks:
        if task['sample_id'] not in eligible:continue
        row=by_id[task['sample_id']]
        candidates=np.array([i for i,a in enumerate(archive) if a['language']!=row['language'] and a['split_group_id']!=row['split_group_id']
            and a['normalized_source_hash']!=row['normalized_source_hash']])
        if not len(candidates):raise RuntimeError('No eligible cross-language demonstration')
        vector=np.array([[np.nan if v is None else v for v in vectors[row['sample_id']].values()]])
        query=normalize(scale.transform(impute.transform(vector)))[0]
        selected=archive[int(candidates[np.argmax(design[candidates]@query)])]
        queries.append(dict(sample_id=task['sample_id'],language=task['language'],specification=task['specification'],buggy=task['buggy'],
            query_source_sha256=hashlib.sha256(task['buggy'].encode()).hexdigest(),example=selected['sample_id'],example_language=selected['language'],
            example_buggy=selected['buggy_code'],example_fixed=selected['fixed_code'],observations=vectors[selected['sample_id']]))
    if not queries:raise RuntimeError('No currently eligible repair tasks')
    pilot=[]
    for language in ('python','java','cpp'):
        language_rows=[r for r in queries if r['language']==language]
        if len(language_rows)<3:raise RuntimeError('Insufficient pilot language population')
        pilot.extend(r['sample_id'] for r in sorted(language_rows,key=lambda r:hashlib.sha256(('prompt-pilot-v1:'+r['sample_id']).encode()).digest())[:3])
    save_json(CACHE/'queries.json',queries)
    save_json(CACHE/'pilot_ids.json',pilot)
    receipt=dict(status='Completed',extractor=VERSION,protocol_sha256=digest(protocol),queries=len(queries),pilot_queries=len(pilot),
        languages={language:sum(r['language']==language for r in queries) for language in ('python','java','cpp')},
        queries_sha256=digest(CACHE/'queries.json'),pilot_ids_sha256=digest(CACHE/'pilot_ids.json'),wall_seconds=time.monotonic()-start,runtime=fingerprint(),
        pbs_job_id=os.getenv('PBS_JOBID'),completed_utc=datetime.now(timezone.utc).isoformat(),
        information_boundary='GPU query inputs contain buggy source/specification only; canonical solutions/tests used only for secure eligibility and later grading')
    save_json(OUT/'preparation/complete.json',receipt);LOG.info('RUN_STATUS=SUCCESS queries=%d pilot=%d',len(queries),len(pilot))


if __name__=='__main__':
    try:main()
    except BaseException:LOG.exception('RUN_STATUS=FAILED');raise
