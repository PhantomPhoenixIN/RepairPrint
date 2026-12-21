"""Seven-arm source generation inside an already leased persistent GPU worker."""
import argparse,difflib,hashlib,json,logging,os,signal,sys,time
from pathlib import Path
from datetime import datetime,timezone

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from transformers import AutoTokenizer,AutoModelForCausalLM

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'scripts'))
from master_research_audit import digest,save_json
STOP=False


def stop(signum,frame):
    global STOP
    STOP=True


def main():
    cli=argparse.ArgumentParser();cli.add_argument('--stage',choices=('pilot','full'),required=True);args=cli.parse_args()
    logs=ROOT/'logs/master_20261221';logs.mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s RepairPrint_prompt_generation %(message)s',handlers=[logging.StreamHandler(),logging.FileHandler(logs/f'prompt_generation_{args.stage}.log')])
    log=logging.getLogger(__name__);signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    base=ROOT/'results/master_20261221/08_program_repair/prompt_content_v4';cache=ROOT/'cache/master_20261221/prompt_content_v4'
    protocol=ROOT/'research_execution/20261221/08_program_repair/prompt_content_protocol_v1.json';config=json.loads(protocol.read_text())
    prep=json.loads((base/'preparation/complete.json').read_text())
    if prep['status']!='Completed' or prep['queries_sha256']!=digest(cache/'queries.json') or prep['protocol_sha256']!=digest(protocol):raise RuntimeError('Preparation invalid')
    if args.stage=='full':
        pilot_grade=json.loads((base/'pilot_scored.complete.json').read_text())
        if pilot_grade['status']!='Completed':raise RuntimeError('Secure pilot grading not complete')
    queries=json.loads((cache/'queries.json').read_text());pilot=set(json.loads((cache/'pilot_ids.json').read_text()))
    if args.stage=='pilot':queries=[q for q in queries if q['sample_id'] in pilot]
    if args.stage=='pilot' and len(queries)!=9:raise RuntimeError('Pilot limit not enforced')
    if torch.cuda.device_count()!=1 or not os.getenv('REPAIRPRINT_GPU_LEASE_JOB'):raise RuntimeError('Persistent one-GPU lease required')
    start=time.monotonic();torch.cuda.reset_peak_memory_stats()
    tokenizer=AutoTokenizer.from_pretrained(config['model'],revision=config['model_revision'],local_files_only=True,trust_remote_code=False)
    model=AutoModelForCausalLM.from_pretrained(config['model'],revision=config['model_revision'],local_files_only=True,trust_remote_code=False,torch_dtype=torch.float16).eval().to('cuda:0')
    identity=hashlib.sha256((digest(protocol)+prep['queries_sha256']+digest(__file__)).encode()).hexdigest()
    destination=cache/'candidates';destination.mkdir(exist_ok=True)
    def reserved(text,budget):return tokenizer.decode(tokenizer(text,add_special_tokens=False).input_ids[:budget],skip_special_tokens=True)
    generated_tokens=0;paths=[]
    for query in queries:
        path=destination/f"{query['sample_id'].replace('/','_')}.parquet"
        if path.exists():
            previous=pq.read_table(path).to_pylist()
            if len(previous)!=35 or any(r['identity']!=identity for r in previous):raise RuntimeError('Existing query generation differs')
            paths.append(str(path.relative_to(ROOT)));continue
        if STOP:raise SystemExit(143)
        header=f"Repair the bug in this {query['language']} program. Return the entire corrected source file, preserving the public entry point, with no explanation.\n\n"
        raw_query=f"Task specification:\n{query['specification']}\nBuggy {query['language']} source:\n{query['buggy']}"
        context=reserved(raw_query,config['max_query_tokens'])
        pair=reserved(f"Historical buggy implementation in {query['example_language']}:\n{query['example_buggy']}\nHistorical corrected implementation:\n{query['example_fixed']}",config['max_example_tokens'])
        def prompt(demo):
            text=header+(demo+'\n\n' if demo else '')+context
            return tokenizer.apply_chat_template([{'role':'user','content':text}],tokenize=False,add_generation_prompt=True)
        pair_tokens=len(tokenizer(prompt(pair),add_special_tokens=False).input_ids)
        target=len(tokenizer(pair,add_special_tokens=False).input_ids)
        filler_ids=tokenizer('Use the target task specification and target program only. '*(target+30),add_special_tokens=False).input_ids
        neutral=min((tokenizer.decode(filler_ids[:max(0,target+delta)],skip_special_tokens=True) for delta in range(-8,9)),
            key=lambda text:abs(len(tokenizer(prompt(text),add_special_tokens=False).input_ids)-pair_tokens))
        if abs(len(tokenizer(prompt(neutral),add_special_tokens=False).input_ids)-pair_tokens)>1:raise RuntimeError('Neutral final-prompt length matching failed')
        difference=''.join(difflib.unified_diff(query['example_buggy'].splitlines(keepends=True),query['example_fixed'].splitlines(keepends=True),n=2))
        observations=', '.join(f'{k}={v}' for k,v in query['observations'].items() if v not in (None,0))
        demos={'none':'','neutral_length':neutral,'normalized_pair':pair,
            'buggy_only':reserved(f"Historical buggy implementation in {query['example_language']}:\n{query['example_buggy']}",config['max_example_tokens']),
            'fixed_only':reserved(f"Historical corrected implementation in {query['example_language']}:\n{query['example_fixed']}",config['max_example_tokens']),
            'diff_only':reserved(f"Historical source edit in {query['example_language']}:\n{difference}",config['max_example_tokens']),
            'observations_only':reserved(f"Source observations from a historical {query['example_language']} program: {observations}",config['max_example_tokens'])}
        seed=config['seed']+int(hashlib.sha256(query['sample_id'].encode()).hexdigest()[:8],16);rows=[]
        for arm in config['arms']:
            if STOP:raise SystemExit(143)
            encoded=tokenizer(prompt(demos[arm]),add_special_tokens=False,return_tensors='pt').to('cuda:0');width=encoded.input_ids.shape[1]
            torch.manual_seed(seed)
            with torch.inference_mode():outputs=model.generate(**encoded,max_new_tokens=config['max_output_tokens'],do_sample=True,
                temperature=config['temperature'],top_p=config['top_p'],num_return_sequences=5,pad_token_id=tokenizer.eos_token_id)
            for ordinal,ids in enumerate(outputs[:,width:]):
                code=tokenizer.decode(ids,skip_special_tokens=True).strip()
                if code.startswith('```'):code=code.split('\n',1)[-1].split('```',1)[0].strip()
                count=int(ids.ne(tokenizer.eos_token_id).sum());generated_tokens+=count
                rows.append(dict(sample_id=query['sample_id'],method=arm,sample=ordinal,seed=seed,example=query['example'] if arm not in ('none','neutral_length') else None,
                    code=code,identity=identity,prompt_tokens=width,tokens=count,raw_query_tokens=len(tokenizer(raw_query,add_special_tokens=False).input_ids),
                    query_truncated=int(len(tokenizer(raw_query,add_special_tokens=False).input_ids)>config['max_query_tokens']),language=query['language']))
        temp=path.with_suffix('.part');pq.write_table(pa.Table.from_pylist(rows),temp,compression='zstd');os.replace(temp,path);paths.append(str(path.relative_to(ROOT)))
        log.info('Checkpointed stage=%s query=%s candidates=%d',args.stage,query['sample_id'],len(rows))
    if len(paths)!=len(queries):raise RuntimeError('Incomplete selected query population')
    save_json(base/f'{args.stage}_generation.complete.json',dict(status='Completed',stage=args.stage,queries=len(queries),candidates=len(queries)*35,
        identity=identity,paths=paths,protocol_sha256=digest(protocol),script_sha256=digest(__file__),
        attempt_wall_seconds=time.monotonic()-start,attempt_generated_tokens=generated_tokens,peak_gpu_bytes=torch.cuda.max_memory_allocated(),
        pbs_job_id=os.getenv('PBS_JOBID'),completed_utc=datetime.now(timezone.utc).isoformat(),pilot_reused_once=args.stage=='full'))
    log.info('RUN_STATUS=SUCCESS stage=%s queries=%d',args.stage,len(queries))


if __name__=='__main__':
    try:main()
    except BaseException:logging.getLogger(__name__).exception('RUN_STATUS=INTERRUPTED_OR_FAILED');raise
