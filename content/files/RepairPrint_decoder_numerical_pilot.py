"""Diagnose non-finite decoder vectors without using labels or repair scores."""
from datetime import datetime, timezone
import fcntl
import gc
import hashlib
import json
import logging
import os
from pathlib import Path
import sys
import time

import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
from master_research_audit import digest, save_json


def main():
    if torch.cuda.device_count() != 1:
        raise RuntimeError('One allocated device required')
    out = ROOT / 'results/master_20261221/04_representation_baselines/decoder_numerical_pilot_v2'
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / 'run.lock').open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s RepairPrint_decoder_numerics %(message)s',
                        handlers=[logging.StreamHandler(), logging.FileHandler(ROOT / 'logs/master_20261221/decoder_numerical_pilot_v2.log')])
    model_id, revision = 'Qwen/Qwen2.5-Coder-1.5B-Instruct', '2e1fd397ee46e1388853d2af2c993145b0f1098a'
    definition = dict(source_sha256=digest(__file__), model=model_id, revision=revision,
        selection='Same ordered eight-source operational pilot; no efficacy labels', context=512,
        variants=['float16_eager', 'float16_sdpa', 'bfloat16_eager', 'bfloat16_sdpa', 'float32_eager'],
        gate='Prefer bfloat16 SDPA: eight finite unit vectors, complete weights, min cosine with finite float32 eager >=0.99, unpadded repetition cosine>=0.999. If this fails, use finite complete-weight float32 eager with unpadded cosine>=0.999; otherwise no release',
        pooling='Validate finite hidden states at every valid token; mask padded positions with zero before float32 mean and L2 normalization')
    protocol = out / 'definition.json'
    if protocol.exists() and json.loads(protocol.read_text())['definition'] != definition:
        raise RuntimeError('Changed numerical pilot definition')
    if not protocol.exists():
        save_json(protocol, dict(definition=definition, frozen_utc=datetime.now(timezone.utc).isoformat()))
    if (out / 'complete.json').exists():
        return
    sample_ids = [json.loads((ROOT / f'results/master_20261221/04_representation_baselines/qwen_decoder_pilot/sample_{i:02d}_context_512.json').read_text())['sample_id'] for i in range(8)]
    wanted = set(sample_ids)
    found = {}
    for batch in pq.ParquetFile(ROOT / 'data/processed/codenet/records.parquet').iter_batches(columns=['sample_id', 'buggy_code'], batch_size=1024):
        found.update({r['sample_id']: r for r in batch.to_pylist() if r['sample_id'] in wanted})
        if len(found) == 8:
            break
    if set(found) != wanted:
        raise RuntimeError('Pilot source identity missing')
    sources = [found[key]['buggy_code'] for key in sample_ids]
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, local_files_only=True, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    results, vectors = {}, {}
    started = time.monotonic()
    for name, dtype, attention in [('float16_eager', torch.float16, 'eager'), ('float16_sdpa', torch.float16, 'sdpa'),
                                    ('bfloat16_eager', torch.bfloat16, 'eager'), ('bfloat16_sdpa', torch.bfloat16, 'sdpa'),
                                    ('float32_eager', torch.float32, 'eager')]:
        marker, array = out / f'{name}.json', out / f'{name}.npy'
        if marker.exists():
            saved = json.loads(marker.read_text())
            if saved.get('vector_sha256'):
                if digest(array) != saved['vector_sha256']:
                    raise RuntimeError('Changed numerical pilot vectors')
                vectors[name] = np.load(array)
            results[name] = saved
            continue
        model = None
        tick = time.monotonic()
        try:
            torch.manual_seed(3407)
            model, loading = AutoModel.from_pretrained(model_id, revision=revision, local_files_only=True, trust_remote_code=False,
                torch_dtype=dtype, attn_implementation=attention, output_loading_info=True)
            model = model.eval().to('cuda:0')
            encoded = tokenizer(sources, return_tensors='pt', padding=True, truncation=True, max_length=512).to('cuda:0')
            torch.cuda.reset_peak_memory_stats()
            with torch.inference_mode():
                hidden = model(**encoded, use_cache=False).last_hidden_state.float()
                valid = encoded['attention_mask'].bool()
                finite_valid = bool(torch.isfinite(hidden[valid]).all())
                finite_padding = bool(torch.isfinite(hidden[~valid]).all())
                pooled = hidden.masked_fill(~valid.unsqueeze(-1), 0).sum(1) / valid.sum(1, keepdim=True)
                value = torch.nn.functional.normalize(pooled, p=2, dim=1).cpu().numpy()
            saved = dict(variant=name, loading=loading, finite_valid_hidden=finite_valid,
                         finite_padding_hidden=finite_padding, finite_vectors=bool(np.isfinite(value).all()),
                         unit_vectors=bool(np.allclose(np.linalg.norm(value,axis=1),1,atol=1e-5)),
                         peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(), wall_seconds=time.monotonic() - tick)
            if saved['finite_vectors']:
                single = tokenizer(sources[0], return_tensors='pt', truncation=True, max_length=512).to('cuda:0')
                with torch.inference_mode():
                    one = model(**single, use_cache=False).last_hidden_state.float().mean(1)
                    one = torch.nn.functional.normalize(one, p=2, dim=1).cpu().numpy()[0]
                saved['unpadded_repetition_cosine'] = float(value[0] @ one)
                with array.with_suffix('.part').open('wb') as handle:
                    np.save(handle, value)
                os.replace(array.with_suffix('.part'), array)
                saved['vector_sha256'] = digest(array)
                vectors[name] = value
            del hidden, encoded, valid, pooled, value
        except Exception as exc:
            saved = dict(variant=name, error=repr(exc), wall_seconds=time.monotonic() - tick)
            logging.exception('Numerical variant failed: %s', name)
        finally:
            del model
            gc.collect()
            torch.cuda.empty_cache()
        save_json(marker, saved)
        results[name] = saved
    chosen = results['bfloat16_sdpa']
    cosine = None
    if 'bfloat16_sdpa' in vectors and 'float32_eager' in vectors:
        cosine = np.sum(vectors['bfloat16_sdpa'] * vectors['float32_eager'], axis=1)
    loading = chosen.get('loading', {})
    passed = (chosen.get('finite_valid_hidden') and chosen.get('finite_vectors') and chosen.get('unit_vectors') and
              not loading.get('missing_keys') and not loading.get('mismatched_keys') and not loading.get('error_msgs') and
              chosen.get('unpadded_repetition_cosine', 0) >= .999 and cosine is not None and bool((cosine >= .99).all()))
    dtype, attention = 'bfloat16', 'sdpa'
    if not passed:
        fallback = results['float32_eager']
        info = fallback.get('loading', {})
        passed = (fallback.get('finite_valid_hidden') and fallback.get('finite_vectors') and fallback.get('unit_vectors') and
                  not info.get('missing_keys') and not info.get('mismatched_keys') and not info.get('error_msgs') and
                  fallback.get('unpadded_repetition_cosine', 0) >= .999)
        dtype, attention = 'float32', 'eager'
    receipt = dict(status='Completed', definition=definition, samples=sample_ids, variants=results,
                   numerical_gate='Passed' if passed else 'Failed',
                   bf16_vs_float32_cosine=None if cosine is None else cosine.tolist(),
                   wall_seconds=time.monotonic() - started, pbs_job_id=os.getenv('PBS_JOBID'),
                   completed_utc=datetime.now(timezone.utc).isoformat())
    save_json(out / 'complete.json', receipt)
    if passed:
        save_json(out / 'finite_gate.complete.json', dict(status='Completed', dtype=dtype, attention=attention,
                  configuration=f'{dtype} / {attention} / masked-fill mean / L2',
                  pilot_sha256=digest(out / 'complete.json')))
    logging.info('RUN_STATUS=SUCCESS diagnostic complete; numerical gate=%s; GPU retained', receipt['numerical_gate'])


if __name__ == '__main__':
    main()
