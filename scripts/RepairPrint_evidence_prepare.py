"""Prepare legal query-evidence interventions from the completed retrieval study."""
from datetime import datetime,timezone
import fcntl,hashlib,json,os
from pathlib import Path
import sys
import pyarrow.parquet as pq
from transformers import AutoTokenizer
from RepairPrint_evidence_prompts import render
from master_research_audit import digest,save_csv,save_json

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/master_20261222/evidence_boundary_v1'
CACHE=ROOT/'cache/master_20261222/evidence_boundary_v1'


def main():
    OUT.mkdir(parents=True,exist_ok=True);CACHE.mkdir(parents=True,exist_ok=True)
    lock=(CACHE/'prepare.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    protocol=ROOT/'research_execution/20261222/evidence_boundary_protocol_v1.json'
    if digest(protocol)!=protocol.with_suffix('.sha256').read_text().split()[0]:raise RuntimeError('Changed frozen protocol')
    config=json.loads(protocol.read_text())
    original=ROOT/'cache/master_20261221/retrieval_action_v4_v2'
    receipt=ROOT/'results/master_20261221/07_retrieval/action_v4_v2/full_generation.complete.json'
    previous=json.loads(receipt.read_text())
    if previous['status']!='Completed':raise RuntimeError('Source generation incomplete')
    for field in ['model','model_revision','candidates_per_arm','seed','temperature','top_p','max_output_tokens','max_query_tokens','max_example_tokens']:
        if config[field]!=previous['configuration'][field]:raise RuntimeError('Generation configuration changed; baseline reuse forbidden')
    identity=dict(protocol_sha256=digest(protocol),implementation_sha256=digest(__file__),
        renderer_sha256=digest(ROOT/'scripts/RepairPrint_evidence_prompts.py'),baseline_receipt_sha256=digest(receipt),
        queries_sha256=digest(original/'queries.json'))
    marker=OUT/'preparation.complete.json'
    if marker.exists():
        old=json.loads(marker.read_text())
        if old['identity']!=identity or digest(CACHE/'queries.json')!=old['queries_sha256']:raise RuntimeError('Changed preparation')
        return
    tokenizer=AutoTokenizer.from_pretrained(config['model'],revision=config['model_revision'],local_files_only=True,trust_remote_code=False)
    selected=[];exclusions=[];manifest=[]
    for query in json.loads((original/'queries.json').read_text()):
        result,reason=render(query,tokenizer,config)
        if reason:
            exclusions.append(dict(sample_id=query['sample_id'],reason=reason));continue
        candidate=original/'candidates'/(query['sample_id'].replace('/','_')+'.parquet')
        old_rows=pq.read_table(candidate).to_pylist()
        for arm,old_arm in [('query_spec_none','none'),('query_spec_pair','normalized_pair')]:
            baseline=[r for r in old_rows if r['method']==old_arm]
            expected=hashlib.sha256(result['prompts'][arm].encode()).hexdigest()
            if len(baseline)!=5 or any(r['identity']!=previous['identity'] or r['prompt_sha256']!=expected for r in baseline):raise RuntimeError('Rendered baseline prompts differ')
        selected.append(dict(sample_id=query['sample_id'],language=query['language'],example=query['examples']['normalized_pair']['sample_id'],
            prompts=result['prompts'],metadata=result['metadata'],baseline_path=str(candidate.relative_to(ROOT)),baseline_sha256=digest(candidate),baseline_identity=previous['identity']))
        for arm,tokens in result['metadata']['prompt_tokens'].items():manifest.append(dict(sample_id=query['sample_id'],language=query['language'],arm=arm,prompt_tokens=tokens,visible_source_sha256=result['metadata']['visible_source_sha256']))
    pilot=[]
    for language in ['python','java','cpp']:
        rows=sorted([q for q in selected if q['language']==language],key=lambda q:hashlib.sha256(('evidence-boundary-v1:'+q['sample_id']).encode()).digest())
        if len(rows)<3:raise RuntimeError('Insufficient pilot tasks')
        pilot.extend(r['sample_id'] for r in rows[:3])
    save_json(CACHE/'queries.json',selected);save_json(CACHE/'pilot_ids.json',pilot)
    save_csv(OUT/'exclusions.csv',exclusions,['sample_id','reason']);save_csv(OUT/'prompt_manifest.csv',manifest)
    save_json(marker,dict(status='Completed',identity=identity,queries=len(selected),excluded=len(exclusions),pilot_queries=9,
        queries_sha256=digest(CACHE/'queries.json'),pilot_sha256=digest(CACHE/'pilot_ids.json'),
        created_utc=datetime.now(timezone.utc).isoformat(),pbs_job_id=os.getenv('PBS_JOBID'),
        scope='Prompt construction only; no new generation outcomes inspected'))
    print(f'Prepared {len(selected)} queries, {len(exclusions)} exclusions',flush=True)


if __name__=='__main__':main()
