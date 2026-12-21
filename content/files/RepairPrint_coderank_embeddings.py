"""Pinned CodeRankEmbed source-only pilot and resumable fixed-context cache."""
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
    cli.add_argument('--context', type=int, choices=[512, 8192], default=512)
    args = cli.parse_args()
    if not os.getenv('REPAIRPRINT_GPU_LEASE_JOB'):
        raise RuntimeError('Persistent GPU lease required')
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    import torch
    from safetensors.torch import load_file
    from transformers import AutoModel, AutoTokenizer
    protocol = ROOT / 'research_execution/20261221/04_representation_baselines/coderank_protocol_v1.json'
    out = ROOT / f'cache/embeddings/master_20261221/coderank_{args.context}'
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / 'run.lock').open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s RepairPrint_coderank %(message)s',
                        handlers=[logging.StreamHandler(), logging.FileHandler(ROOT / f'logs/master_20261221/coderank_{args.stage}_{args.context}.log')])
    log = logging.getLogger(__name__)
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    model_path = ROOT / 'content/models/coderankembed-3c4b60807d71f79b43f3c4363786d9493691f8b1'
    acquisition = ROOT / 'results/master_20261221/04_representation_baselines/coderank_acquisition.complete.json'
    saved = json.loads(acquisition.read_text())
    if saved['status'] != 'Completed' or (model_path / 'pytorch_model.bin').exists():
        raise RuntimeError('Verified safetensors-only checkpoint required')
    for name, expected in saved['checksums'].items():
        if digest(model_path / name) != expected:
            raise RuntimeError(f'Changed pinned model file: {name}')
    config = dict(protocol_sha256=digest(protocol), source_sha256=digest(__file__),
                  acquisition_sha256=digest(acquisition), context=args.context,
                  pooling='CLS + L2', precision='float32', dimensions=768, seed=3407,
                  package_versions=dict(torch=torch.__version__,
                                        transformers=__import__('transformers').__version__,
                                        einops=__import__('einops').__version__))
    config_path = out / 'configuration.json'
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise RuntimeError('Changed embedding definition; version the output')
    save_json(config_path, config)
    if args.stage == 'full' and not (out / 'pilot.complete.json').exists():
        raise RuntimeError('Validated pilot required before full cache')
    started = time.monotonic()
    start_utc = datetime.now(timezone.utc).isoformat()
    torch.manual_seed(3407)
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError('One leased CUDA device required')
    torch.cuda.reset_peak_memory_stats()
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
    model = AutoModel.from_pretrained(str(model_path), local_files_only=True, trust_remote_code=True)
    # The pinned custom loader uses strict=False. Enforce checkpoint completeness independently.
    state = load_file(str(model_path / 'model.safetensors'))
    model.load_state_dict(state, strict=True)
    del state
    model = model.eval().float().to('cuda:0')
    rows_done = tokens_done = 0
    batch_size = 8 if args.context == 512 else 1

    def embed(sources):
        encoded = tokenizer(sources, padding=True, truncation=True, max_length=args.context, return_tensors='pt')
        encoded = {key: value.to('cuda:0') for key, value in encoded.items()}
        with torch.inference_mode():
            hidden = model(**encoded).last_hidden_state[:, 0].float()
            vectors = torch.nn.functional.normalize(hidden, p=2, dim=1).cpu().numpy()
        if vectors.shape != (len(sources), 768) or not np.isfinite(vectors).all():
            raise RuntimeError('Invalid embedding values/dimension')
        if not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5):
            raise RuntimeError('Non-unit embedding')
        return vectors, encoded['attention_mask'].sum(1).cpu().tolist()

    if args.stage == 'pilot':
        records = pq.read_table(ROOT / 'data/processed/public/records.parquet',
                                columns=['sample_id', 'language', 'buggy_code']).to_pylist()
        for batch in pq.ParquetFile(ROOT / 'data/processed/codenet/records.parquet').iter_batches(
                columns=['sample_id', 'language', 'buggy_code'], batch_size=2048):
            records.extend(r for r in batch.to_pylist() if r['language'] == 'c')
        selected = []
        for language in ['python', 'java', 'c', 'cpp']:
            selected.extend(sorted([r for r in records if r['language'] == language],
                                   key=lambda r: hashlib.sha256(('coderank_pilot:' + r['sample_id']).encode()).digest())[:2])
        if len(selected) != 8:
            raise RuntimeError('Pilot lacks two sources in each language')
        vectors, tokens = embed([r['buggy_code'] for r in selected])
        repeat, _ = embed([selected[0]['buggy_code']])
        difference = float(np.max(np.abs(vectors[0] - repeat[0])))
        if difference > 1e-5:
            raise RuntimeError('Batching repetition disagrees beyond pilot tolerance')
        # Deliberately synthetic resource stress, never treated as an empirical program result.
        stress = 'int count = 0;\n' * args.context
        _, stress_tokens = embed([stress])
        rows_done, tokens_done = len(selected), sum(tokens) + sum(stress_tokens)
        details = dict(samples=[r['sample_id'] for r in selected], batching_max_abs_difference=difference,
                       stress_tokens=stress_tokens, stress_kind='Synthetic resource check only')
    else:
        manifests = []
        for cohort in ['public', 'codenet']:
            source = ROOT / f'data/processed/{cohort}/records.parquet'
            folder = out / cohort
            folder.mkdir(exist_ok=True)
            identity = dict(path=str(source.relative_to(ROOT)), sha256=digest(source), rows=pq.ParquetFile(source).metadata.num_rows)
            previous = folder / 'input.json'
            if previous.exists() and json.loads(previous.read_text()) != identity:
                raise RuntimeError('Changed embedding population')
            save_json(previous, identity)
            cohort_rows = 0
            for number, batch in enumerate(pq.ParquetFile(source).iter_batches(columns=['sample_id', 'language', 'buggy_code'], batch_size=512)):
                path = folder / f'{number:06d}.parquet'
                marker = folder / f'{number:06d}.json'
                records = batch.to_pylist()
                if marker.exists():
                    receipt = json.loads(marker.read_text())
                    if receipt['rows'] != len(records) or digest(path) != receipt['sha256']:
                        raise RuntimeError('Invalid completed shard')
                else:
                    values, offset = [], 0
                    while offset < len(records):
                        if STOP:
                            raise SystemExit(143)
                        current = records[offset:offset + batch_size]
                        try:
                            vectors, tokens = embed([r['buggy_code'] for r in current])
                        except torch.cuda.OutOfMemoryError:
                            if batch_size == 1:
                                raise
                            batch_size = max(1, batch_size // 2)
                            torch.cuda.empty_cache()
                            log.warning('Recoverable OOM; reducing batch to %d', batch_size)
                            continue
                        values.extend(dict(sample_id=r['sample_id'], language=r['language'],
                                           source_sha256=hashlib.sha256(r['buggy_code'].encode()).hexdigest(),
                                           tokens=int(t), embedding=v.tolist()) for r, v, t in zip(current, vectors, tokens))
                        offset += len(current)
                    temporary = path.with_suffix('.part')
                    pq.write_table(pa.Table.from_pylist(values), temporary, compression='zstd')
                    os.replace(temporary, path)
                    receipt = dict(rows=len(records), tokens=sum(r['tokens'] for r in values),
                                   sha256=digest(path), batch_size=batch_size)
                    save_json(marker, receipt)
                    log.info('Checkpoint cohort=%s shard=%d rows=%d', cohort, number, len(records))
                cohort_rows += receipt['rows']
                rows_done += receipt['rows']
                tokens_done += receipt['tokens']
                manifests.append(dict(path=str(path.relative_to(ROOT)), **receipt))
            if cohort_rows != identity['rows']:
                raise RuntimeError('Incomplete population')
            save_json(folder / 'complete.json', dict(status='Completed', configuration=config, input=identity, rows=cohort_rows))
        details = dict(shards=manifests, scope='Representation cache only, no efficacy claim')
    duration = time.monotonic() - started
    usage = resource.getrusage(resource.RUSAGE_SELF)
    receipt = dict(status='Completed', configuration=config, stage=args.stage, rows=rows_done,
                   input_tokens=tokens_done, generated_tokens=0, details=details,
                   start_utc=start_utc, end_utc=datetime.now(timezone.utc).isoformat(),
                   attempt_wall_seconds=duration, attempt_gpu_hours_interval=duration / 3600,
                   cpu_seconds=usage.ru_utime + usage.ru_stime, peak_host_rss_kib=usage.ru_maxrss,
                   peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),
                   peak_gpu_reserved_bytes=torch.cuda.max_memory_reserved(),
                   pbs_job_id=os.getenv('PBS_JOBID'), device_uuid=os.getenv('CUDA_VISIBLE_DEVICES'),
                   timing_scope='Current attempt; cached rows included in population totals, not newly processed throughput')
    save_json(out / ('pilot.complete.json' if args.stage == 'pilot' else 'complete.json'), receipt)
    save_json(ROOT / f'results/master_20261221/04_representation_baselines/coderank_{args.stage}_{args.context}.json', receipt)
    log.info('RUN_STATUS=SUCCESS stage=%s rows=%d; GPU remains retained', args.stage, rows_done)


if __name__ == '__main__':
    main()
