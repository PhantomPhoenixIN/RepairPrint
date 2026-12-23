"""Six-arm fixed-source query-evidence intervention on the retained GPU."""
import argparse
from datetime import datetime,timezone
import fcntl,hashlib,json,logging,os,resource,signal,sys,time
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'scripts'))
from master_research_audit import digest,save_json
STOP=False


def stop(signum,frame):
    global STOP
    STOP=True


def main():
    cli=argparse.ArgumentParser();cli.add_argument('--stage',choices=['pilot','full'],required=True);args=cli.parse_args()
    if not os.getenv('REPAIRPRINT_GPU_LEASE_JOB') or torch.cuda.device_count()!=1:raise RuntimeError('Persistent one-GPU lease required')
    OUT=ROOT/'results/master_20261222/evidence_boundary_v1';CACHE=ROOT/'cache/master_20261222/evidence_boundary_v1'
    protocol=ROOT/'research_execution/20261222/evidence_boundary_protocol_v1.json'
    config=json.loads(protocol.read_text())
    if digest(protocol)!=protocol.with_suffix('.sha256').read_text().split()[0]:raise RuntimeError('Protocol changed')
    prep=json.loads((OUT/'preparation.complete.json').read_text())
    if prep['status']!='Completed' or digest(CACHE/'queries.json')!=prep['queries_sha256']:raise RuntimeError('Invalid prepared prompts')
    if args.stage=='full' and json.loads((OUT/'pilot_scored.complete.json').read_text())['status']!='Completed':raise RuntimeError('Secure pilot gate not passed')
    lock=(CACHE/'generation.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    identity=hashlib.sha256((digest(protocol)+prep['queries_sha256']+digest(__file__)).encode()).hexdigest()
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s RepairPrint_evidence_generation %(message)s',
        handlers=[logging.StreamHandler(),logging.FileHandler(ROOT/f'logs/master_20261221/evidence_generation_{args.stage}.log')])
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    queries=json.loads((CACHE/'queries.json').read_text());pilot=set(json.loads((CACHE/'pilot_ids.json').read_text()))
    if args.stage=='pilot':queries=[q for q in queries if q['sample_id'] in pilot]
    if args.stage=='pilot' and len(queries)!=9:raise RuntimeError('Pilot count not nine')
    started=time.monotonic();start_utc=datetime.now(timezone.utc).isoformat();torch.cuda.reset_peak_memory_stats()
    tokenizer=AutoTokenizer.from_pretrained(config['model'],revision=config['model_revision'],local_files_only=True,trust_remote_code=False)
    model=AutoModelForCausalLM.from_pretrained(config['model'],revision=config['model_revision'],local_files_only=True,trust_remote_code=False,torch_dtype=torch.float16).eval().to('cuda:0')
    destination=CACHE/'candidates';destination.mkdir(exist_ok=True)
    paths=[];generated_tokens=0;reused=0
    for query in queries:
        output=destination/(query['sample_id'].replace('/','_')+'.parquet')
        if output.exists():
            saved=pq.read_table(output,columns=['identity']).column(0).to_pylist()
            if len(saved)!=30 or any(v!=identity for v in saved):raise RuntimeError('Changed completed query')
            paths.append(str(output.relative_to(ROOT)));continue
        if STOP:raise SystemExit(143)
        baseline=ROOT/query['baseline_path']
        if digest(baseline)!=query['baseline_sha256']:raise RuntimeError('Baseline candidate file changed')
        old_rows=pq.read_table(baseline).to_pylist()
        if any(r['identity']!=query['baseline_identity'] for r in old_rows):raise RuntimeError('Baseline identity mismatch')
        rows=[];seed=config['seed']+int(hashlib.sha256(query['sample_id'].encode()).hexdigest()[:8],16)
        for arm in config['arms']:
            if STOP:raise SystemExit(143)
            prompt=query['prompts'][arm];prompt_sha=hashlib.sha256(prompt.encode()).hexdigest()
            common=dict(sample_id=query['sample_id'],language=query['language'],method=arm,seed=seed,
                example=query['example'] if arm.endswith('_pair') else None,identity=identity,prompt_sha256=prompt_sha,
                prompt_tokens=query['metadata']['prompt_tokens'][arm],visible_source_sha256=query['metadata']['visible_source_sha256'],
                query_specification_present=arm.startswith('query_spec_'),neutral_padding='_neutral_' in arm)
            if arm in ['query_spec_none','query_spec_pair']:
                old_method='none' if arm.endswith('_none') else 'normalized_pair'
                originals=[r for r in old_rows if r['method']==old_method]
                if len(originals)!=5 or any(r['prompt_sha256']!=prompt_sha for r in originals):raise RuntimeError('Reuse prompt mismatch')
                for r in originals:rows.append(dict(common,sample=r['sample'],code=r['code'],tokens=r['tokens'],
                    reused_from=query['baseline_path'],original_candidate_sha256=query['baseline_sha256'],original_method=old_method))
                reused+=5;continue
            encoded=tokenizer(prompt,add_special_tokens=False,return_tensors='pt').to('cuda:0');width=encoded.input_ids.shape[1]
            torch.manual_seed(seed)
            with torch.inference_mode():
                sequences=model.generate(**encoded,max_new_tokens=config['max_output_tokens'],do_sample=True,
                    temperature=config['temperature'],top_p=config['top_p'],num_return_sequences=5,pad_token_id=tokenizer.eos_token_id)
            for ordinal,ids in enumerate(sequences[:,width:]):
                code=tokenizer.decode(ids,skip_special_tokens=True).strip()
                if code.startswith('```'):code=code.split('\n',1)[-1].split('```',1)[0].strip()
                count=int(ids.ne(tokenizer.eos_token_id).sum());generated_tokens+=count
                rows.append(dict(common,sample=ordinal,code=code,tokens=count,reused_from=None,original_candidate_sha256=None,original_method=None))
        if len(rows)!=30:raise RuntimeError('Incomplete candidate budget')
        temporary=output.with_suffix('.part');pq.write_table(pa.Table.from_pylist(rows),temporary,compression='zstd');os.replace(temporary,output)
        paths.append(str(output.relative_to(ROOT)))
        logging.info('Checkpoint stage=%s query=%s candidates=30',args.stage,query['sample_id'])
    duration=time.monotonic()-started;usage=resource.getrusage(resource.RUSAGE_SELF)
    save_json(OUT/f'{args.stage}_generation.complete.json',dict(status='Completed',stage=args.stage,queries=len(queries),candidates=30*len(queries),paths=paths,
        identity=identity,configuration=config,implementation_sha256=digest(__file__),preparation_sha256=digest(OUT/'preparation.complete.json'),
        start_utc=start_utc,end_utc=datetime.now(timezone.utc).isoformat(),attempt_wall_seconds=duration,attempt_gpu_hours_interval=duration/3600,
        attempt_generated_tokens=generated_tokens,attempt_reused_candidates=reused,cpu_seconds=usage.ru_utime+usage.ru_stime,peak_host_rss_kib=usage.ru_maxrss,
        peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),peak_gpu_reserved_bytes=torch.cuda.max_memory_reserved(),
        model_attention=model.config._attn_implementation,precision='float16',torch=torch.__version__,transformers=__import__('transformers').__version__,
        pbs_job_id=os.getenv('PBS_JOBID'),device_uuid=os.getenv('CUDA_VISIBLE_DEVICES'),
        scope='Query-evidence intervention; paired arms also contain historical correction evidence; reused candidates are not independent sampling'))
    logging.info('RUN_STATUS=SUCCESS stage=%s; GPU remains retained',args.stage)


if __name__=='__main__':main()
