"""Describe frozen Python-oracle span differences without changing either parser."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq
from master_research_audit import digest, save_csv, save_json

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/master_20261221/02_extractor_validation/python_spans_v1'


def main():
    source = OUT / 'comparisons.csv'
    with source.open() as handle:
        rows = [row for row in csv.DictReader(handle) if row['exact_span_agreement'] == 'False']
    wanted = {row['sample_id'] for row in rows}
    sources = {}
    for cohort in ['public', 'codenet']:
        for batch in pq.ParquetFile(ROOT / f'data/processed/{cohort}/records.parquet').iter_batches(columns=['sample_id', 'buggy_code'], batch_size=1024):
            sources.update({r['sample_id']: r['buggy_code'].encode() for r in batch.to_pylist() if r['sample_id'] in wanted})
    details = []
    for row in rows:
        expected = Counter(tuple(pair) for pair in json.loads(row['expected_span_bytes']))
        actual = Counter(tuple(pair) for pair in json.loads(row['observed_span_bytes']))
        missing = sorted((expected - actual).elements())
        extra = sorted((actual - expected).elements())
        if len(missing) != len(extra):
            raise RuntimeError('Count equality unexpectedly absent')
        for (a, b), (c, d) in zip(missing, extra):
            text = sources[row['sample_id']]
            right = text[b:d].decode() if a == c and d >= b else None
            if right is not None and right.strip() and all(not line.strip() or line.lstrip().startswith('#') for line in right.splitlines()):
                category = 'Tree-sitter span includes trailing comments; CPython ends at last syntactic token'
            elif right is not None and not right.strip():
                category = 'Trailing whitespace boundary difference'
            else:
                category = 'Other boundary difference; unresolved manual review'
            details.append(dict(sample_id=row['sample_id'], coordinate=row['coordinate'], expected_start=a,
                                expected_end=b, observed_start=c, observed_end=d,
                                source_sha256=hashlib.sha256(text).hexdigest(), category=category))
    save_csv(OUT / 'span_boundary_review.csv', details)
    counts = Counter(row['category'] for row in details)
    save_json(OUT / 'span_boundary_review.json', dict(status='Completed', input_sha256=digest(source),
              implementation_sha256=digest(__file__), differing_span_pairs=len(details), categories=dict(counts),
              scope='Deterministic text-boundary categorization only; not independent human annotation, no oracle redefinition or retroactive score correction'))
    print(dict(counts), flush=True)


if __name__ == '__main__':
    main()
