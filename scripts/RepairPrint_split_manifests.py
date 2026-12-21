"""Release exact membership of controlled outer and inner grouped partitions.

This records the deterministic partitions already used by the controlled probes;
it does not retrospectively preregister their already observed outcomes.
"""
import csv
import fcntl
import json
import os
from pathlib import Path
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.model_selection import GroupShuffleSplit
from repairprint.experiments import audit, split
from master_research_audit import digest, save_csv, save_json

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/master_20261221/03_data_integrity/controlled_split_manifests'
SEEDS = [42, 123, 2026, 3407, 7777]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lock = (OUT / 'run.lock').open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    configuration = dict(seeds=SEEDS, outer_test_fraction=.2, inner_dev_fraction=.2,
                         inner_seed_offset=911, source_sha256=digest(__file__),
                         scope='Exact membership replay; exploratory, not retrospective preregistration')
    config_path = OUT / 'configuration.json'
    if config_path.exists() and json.loads(config_path.read_text()) != configuration:
        raise RuntimeError('Changed manifest implementation; use a new version')
    save_json(config_path, configuration)
    summaries = []
    for cohort, dataset in [('public', 'debugbench'), ('codenet', 'codenet')]:
        source = ROOT / f'data/processed/{cohort}/records.parquet'
        field = 'benchmark_category' if cohort == 'public' else 'execution_status'
        columns = ['sample_id', 'dataset_id', 'language', 'split_group_id', 'problem_id',
                   'source_hash', 'normalized_source_hash', 'pair_hash', field,
                   'repair_available', 'specification']
        records = [r for r in pq.read_table(source, columns=columns).to_pylist()
                   if r['dataset_id'] == dataset and r[field] and
                   (cohort != 'public' or (r['repair_available'] and r['specification']))]
        inputs = dict(records_sha256=digest(source), population=len(records))
        for grouping in ['original', '0.80', '0.90', '0.95']:
            component_sha = None
            groups = [r['split_group_id'] for r in records]
            if grouping != 'original':
                path = ROOT / f'results/master_20261221/03_data_integrity/near_duplicates/components_{grouping}.csv'
                component_sha = digest(path)
                with path.open() as handle:
                    lookup = {r['sample_id']: r['augmented_component'] for r in csv.DictReader(handle)}
                groups = [lookup[r['sample_id']] for r in records]
            groups = np.asarray(groups)
            joined = [dict(r, split_group_id=g) for r, g in zip(records, groups)]
            for seed in SEEDS:
                name = f'{dataset}_{grouping}_{seed}'
                output, marker = OUT / f'{name}.parquet', OUT / f'{name}.json'
                identity = dict(configuration=configuration, inputs=inputs,
                                components_sha256=component_sha, grouping=grouping, seed=seed)
                if marker.exists():
                    receipt = json.loads(marker.read_text())
                    if receipt['identity'] != identity or digest(output) != receipt['sha256']:
                        raise RuntimeError('Invalid saved split manifest')
                    summaries.extend(receipt['summary'])
                    continue
                tick = time.monotonic()
                train, test = split(groups, seed)
                audit(joined, train, test)
                a, b = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=seed + 911)
                            .split(train, groups=groups[train]))
                fit, dev = train[a], train[b]
                audit(joined, fit, dev)
                roles = np.full(len(records), 'test', dtype=object)
                roles[fit], roles[dev] = 'fit', 'development'
                rows = [dict(sample_id=r['sample_id'], group=str(g), role=role,
                             language=r['language'], native_label=r[field])
                        for r, g, role in zip(records, groups, roles)]
                temporary = output.with_suffix('.part')
                pq.write_table(pa.Table.from_pylist(rows), temporary, compression='zstd')
                os.replace(temporary, output)
                summary = []
                for role in ['fit', 'development', 'test']:
                    indices = np.flatnonzero(roles == role)
                    for language in sorted({records[i]['language'] for i in indices}):
                        for label in sorted({records[i][field] for i in indices}):
                            members = [i for i in indices if records[i]['language'] == language and records[i][field] == label]
                            if members:
                                summary.append(dict(dataset=dataset, grouping=grouping, seed=seed,
                                                    role=role, language=language, label=label,
                                                    records=len(members), groups=len(set(groups[members]))))
                save_json(marker, dict(status='Completed', identity=identity, rows=len(rows),
                                       sha256=digest(output), summary=summary,
                                       wall_seconds=time.monotonic() - tick))
                summaries.extend(summary)
                print(f'Validated {name}: {len(rows)} records', flush=True)
    save_csv(OUT / 'partition_distributions.csv', summaries)
    save_json(OUT / 'complete.json', dict(status='Completed', manifests=40,
              configuration=configuration,
              limitation='All-eligible populations only; subset-specific membership requires replay on that subset'))


if __name__ == '__main__':
    main()
