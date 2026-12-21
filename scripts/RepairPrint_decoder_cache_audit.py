"""Exhaustively check numerical validity of the preserved decoder-v1 cache."""
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from master_research_audit import digest, save_csv, save_json

ROOT = Path(__file__).resolve().parents[1]


def main():
    cache = ROOT / 'cache/embeddings/master_20261221/qwen_decoder_512'
    output = ROOT / 'results/master_20261221/04_representation_baselines/decoder_v1_cache_audit'
    output.mkdir(parents=True, exist_ok=True)
    lock = (output / 'run.lock').open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    definition = dict(source_sha256=digest(__file__), cache_receipt_sha256=digest(cache / 'complete.json'),
                      checks='Every row finite in all 1536 coordinates, nonzero unit L2 norm within 1e-5, shard digest unchanged')
    if (output / 'complete.json').exists():
        if json.loads((output / 'complete.json').read_text())['definition'] != definition:
            raise RuntimeError('Changed cache audit inputs')
        return
    rows = []
    for cohort in ['public', 'codenet']:
        for path in sorted((cache / cohort).glob('[0-9]*.parquet')):
            marker = json.loads(path.with_suffix('.json').read_text())
            if digest(path) != marker['sha256']:
                raise RuntimeError('Cache changed after original receipt')
            table = pq.read_table(path, columns=['embedding'])
            values = table.column(0).combine_chunks().values.to_numpy().reshape(len(table), 1536)
            finite = np.isfinite(values).all(axis=1)
            unit = np.isclose(np.linalg.norm(values, axis=1), 1, atol=1e-5)
            rows.append(dict(cohort=cohort, shard=path.name, rows=len(table), finite_rows=int(finite.sum()),
                             all_nan_rows=int(np.isnan(values).all(axis=1).sum()), valid_unit_rows=int((finite & unit).sum())))
    save_csv(output / 'per_shard.csv', rows)
    total, valid = sum(r['rows'] for r in rows), sum(r['valid_unit_rows'] for r in rows)
    save_json(output / 'complete.json', dict(status='Completed', cache_validity='Passed' if valid == total else 'Failed',
              rows=total, valid_rows=valid, invalid_rows=total - valid,
              all_nan_rows=sum(r['all_nan_rows'] for r in rows), definition=definition,
              completed_utc=datetime.now(timezone.utc).isoformat(),
              scope='Numerical audit only; invalid caches and all prior receipts preserved'))
    print(f'Checked {total} rows; valid vectors={valid}', flush=True)


if __name__ == '__main__':
    main()
