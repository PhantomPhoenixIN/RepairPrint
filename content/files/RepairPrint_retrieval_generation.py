"""Controlled retrieval-selection study on the retained GPU worker."""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import logging
import os
from pathlib import Path
import resource
import signal
import sys
import time

import pyarrow as pa
import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
from master_research_audit import digest, save_json

STOP = False


def interrupted(signum, frame):
    global STOP
    STOP = True


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--stage', choices=['pilot', 'full'], required=True)
    args = cli.parse_args()
    if not os.getenv('REPAIRPRINT_GPU_LEASE_JOB') or torch.cuda.device_count() != 1:
        raise RuntimeError('Persistent one-device GPU lease required')
    out = ROOT / 'results/master_20261221/07_retrieval/action_v4_v2'
    cache = ROOT / 'cache/master_20261221/retrieval_action_v4_v2'
    protocol = ROOT / 'research_execution/20261221/07_retrieval/retrieval_action_protocol_v2.json'
    config = json.loads(protocol.read_text())
    if digest(protocol) != protocol.with_suffix('.sha256').read_text().split()[0]:
        raise RuntimeError('Changed frozen protocol')
    preparation = json.loads((out / 'preparation.complete.json').read_text())
    if preparation['status'] != 'Completed' or preparation['queries_sha256'] != digest(cache / 'queries.json'):
        raise RuntimeError('Invalid prepared population')
    if args.stage == 'full' and json.loads((out / 'pilot_scored.complete.json').read_text())['status'] != 'Completed':
        raise RuntimeError('Secure pilot grading required')
    old_cache = ROOT / 'cache/master_20261221/prompt_content_v4'
    old_protocol = ROOT / 'research_execution/20261221/08_program_repair/prompt_content_protocol_v1.json'
    old_config = json.loads(old_protocol.read_text())
    parameters = ['model', 'model_revision', 'seed', 'temperature', 'top_p', 'max_output_tokens', 'max_query_tokens', 'max_example_tokens', 'candidates_per_arm']
    if any(old_config[key] != config[key] for key in parameters):
        raise RuntimeError('Baseline generation parameters differ; reuse forbidden')
    expected_old_identity = hashlib.sha256((digest(old_protocol) + digest(old_cache / 'queries.json')
                                          + digest(ROOT / 'content/files/RepairPrint_prompt_generation.py')).encode()).hexdigest()
    old_queries = {q['sample_id']: q for q in json.loads((old_cache / 'queries.json').read_text())}
    identity = hashlib.sha256((digest(protocol) + preparation['queries_sha256'] + digest(__file__)).encode()).hexdigest()
    destination = cache / 'candidates'
    destination.mkdir(parents=True, exist_ok=True)
    lock = (cache / 'generation.lock').open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s RepairPrint_retrieval_generation %(message)s',
                        handlers=[logging.StreamHandler(), logging.FileHandler(ROOT / f'logs/master_20261221/retrieval_generation_{args.stage}.log')])
    log = logging.getLogger(__name__)
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    queries = json.loads((cache / 'queries.json').read_text())
    pilot = set(json.loads((cache / 'pilot_ids.json').read_text()))
    if args.stage == 'pilot':
        queries = [q for q in queries if q['sample_id'] in pilot]
        if len(queries) != 9:
            raise RuntimeError('Pilot population differs from nine fixed queries')
    started = time.monotonic()
    start_utc = datetime.now(timezone.utc).isoformat()
    torch.cuda.reset_peak_memory_stats()
    tokenizer = AutoTokenizer.from_pretrained(config['model'], revision=config['model_revision'], local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(config['model'], revision=config['model_revision'], local_files_only=True,
                                                trust_remote_code=False, torch_dtype=torch.float16).eval().to('cuda:0')
    paths = []
    generated_tokens = reused_candidates = 0
    for query in queries:
        output = destination / (query['sample_id'].replace('/', '_') + '.parquet')
        if output.exists():
            saved = pq.read_table(output, columns=['identity']).column(0).to_pylist()
            if len(saved) != 40 or any(value != identity for value in saved):
                raise RuntimeError('Invalid completed query cache')
            paths.append(str(output.relative_to(ROOT)))
            continue
        if STOP:
            raise SystemExit(143)
        old_query = old_queries[query['sample_id']]
        def reserve(text, budget):
            return tokenizer.decode(tokenizer(text, add_special_tokens=False).input_ids[:budget], skip_special_tokens=True)
        def render(q, example):
            header = f"Repair the bug in this {q['language']} program. Return the entire corrected source file, preserving the public entry point, with no explanation.\n\n"
            context = reserve(f"Task specification:\n{q['specification']}\nBuggy {q['language']} source:\n{q['buggy']}", config['max_query_tokens'])
            pair = reserve(f"Historical buggy implementation in {example['language']}:\n{example['buggy']}\nHistorical corrected implementation:\n{example['fixed']}", config['max_example_tokens']) if example else ''
            return tokenizer.apply_chat_template([dict(role='user', content=header + (pair + '\n\n' if pair else '') + context)],
                                                  tokenize=False, add_generation_prompt=True)
        old_pair = dict(language=old_query['example_language'], buggy=old_query['example_buggy'], fixed=old_query['example_fixed'])
        baseline = ROOT / query['baseline_candidate_path']
        old_rows = pq.read_table(baseline).to_pylist()
        if len(old_rows) != 35 or any(r['identity'] != expected_old_identity for r in old_rows):
            raise RuntimeError('Baseline source identity is invalid')
        baseline_sha = digest(baseline)
        rows = []
        seed = config['seed'] + int(hashlib.sha256(query['sample_id'].encode()).hexdigest()[:8], 16)
        for arm in config['arms']:
            if STOP:
                raise SystemExit(143)
            example = None if arm == 'none' else query['examples'][arm]
            prompt = render(query, example)
            prompt_sha = hashlib.sha256(prompt.encode()).hexdigest()
            can_reuse = arm in ['none', 'normalized_pair'] and prompt == render(old_query, None if arm == 'none' else old_pair)
            if can_reuse:
                copied = [r for r in old_rows if r['method'] == arm]
                if len(copied) != 5:
                    raise RuntimeError('Missing baseline candidates')
                for row in copied:
                    rows.append(dict(row, identity=identity, reused_from=str(baseline.relative_to(ROOT)),
                                     example=None if example is None else example['sample_id'],
                                     original_candidate_sha256=baseline_sha, prompt_sha256=prompt_sha,
                                     selection_evidence='No example' if arm == 'none' else example['evidence']))
                reused_candidates += 5
                continue
            encoded = tokenizer(prompt, add_special_tokens=False, return_tensors='pt').to('cuda:0')
            width = encoded.input_ids.shape[1]
            torch.manual_seed(seed)
            with torch.inference_mode():
                outputs = model.generate(**encoded, max_new_tokens=config['max_output_tokens'], do_sample=True,
                                         temperature=config['temperature'], top_p=config['top_p'], num_return_sequences=5,
                                         pad_token_id=tokenizer.eos_token_id)
            raw_query = f"Task specification:\n{query['specification']}\nBuggy {query['language']} source:\n{query['buggy']}"
            raw_tokens = len(tokenizer(raw_query, add_special_tokens=False).input_ids)
            for ordinal, ids in enumerate(outputs[:, width:]):
                source = tokenizer.decode(ids, skip_special_tokens=True).strip()
                if source.startswith('```'):
                    source = source.split('\n', 1)[-1].split('```', 1)[0].strip()
                count = int(ids.ne(tokenizer.eos_token_id).sum())
                generated_tokens += count
                rows.append(dict(sample_id=query['sample_id'], method=arm, sample=ordinal, seed=seed,
                                 example=None if example is None else example['sample_id'], code=source, identity=identity, prompt_tokens=width,
                                 tokens=count, raw_query_tokens=raw_tokens, query_truncated=int(raw_tokens > config['max_query_tokens']),
                                 language=query['language'], reused_from=None, original_candidate_sha256=None,
                                 prompt_sha256=prompt_sha, selection_evidence='No example' if example is None else example['evidence']))
        if len(rows) != 40:
            raise RuntimeError('Incomplete query budget')
        temporary = output.with_suffix('.part')
        pq.write_table(pa.Table.from_pylist(rows), temporary, compression='zstd')
        os.replace(temporary, output)
        paths.append(str(output.relative_to(ROOT)))
        log.info('Checkpoint query=%s candidates=40', query['sample_id'])
    duration = time.monotonic() - started
    usage = resource.getrusage(resource.RUSAGE_SELF)
    save_json(out / f'{args.stage}_generation.complete.json', dict(status='Completed', stage=args.stage,
              queries=len(queries), candidates=len(queries) * 40, paths=paths, identity=identity,
              configuration=config, script_sha256=digest(__file__),
              attempt_wall_seconds=duration, attempt_gpu_hours_interval=duration / 3600,
              attempt_generated_tokens=generated_tokens, attempt_reused_candidates=reused_candidates,
              start_utc=start_utc, end_utc=datetime.now(timezone.utc).isoformat(),
              cpu_seconds=usage.ru_utime + usage.ru_stime, peak_host_rss_kib=usage.ru_maxrss,
              peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(), peak_gpu_reserved_bytes=torch.cuda.max_memory_reserved(),
              precision='float16', torch=torch.__version__, torch_cuda=torch.version.cuda,
              pbs_job_id=os.getenv('PBS_JOBID'), device_uuid=os.getenv('CUDA_VISIBLE_DEVICES'),
              accounting='Current attempt only; reuse and pilot continuation are not independent replications'))
    log.info('RUN_STATUS=SUCCESS stage=%s queries=%d; persistent GPU retained', args.stage, len(queries))


if __name__ == '__main__':
    main()
