"""Independent task-stratified closed-subset check of LSH candidate recall.

Select by native task/language and fixed hashes, never by observed LSH edges.
The earlier random subset had zero positive pairs; retain that inconclusive run.
"""
from collections import defaultdict
from datetime import datetime, timezone
import fcntl
import hashlib
import itertools
import json
from pathlib import Path
import sqlite3
import zlib

import numpy as np
import pyarrow.parquet as pq
from master_research_audit import digest, save_csv, save_json

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/master_20261221/03_data_integrity/lsh_recall_followup_v1'


def rank(value):
    return hashlib.sha256(('lsh_recall_followup_v1:' + value).encode()).digest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lock = (OUT / 'run.lock').open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    definition = dict(source_sha256=digest(__file__), groups_per_language=50,
                      maximum_sources_per_group=20, thresholds=[.8, .9, .95],
                      selection='Native dataset/problem/language groups with >=2 records; fixed hash ranks; no edge lookup',
                      analysis='Exploratory follow-up after zero-positive random diagnostic; task-neighbor enriched, not global recall')
    protocol = OUT / 'definition.json'
    if protocol.exists():
        saved = json.loads(protocol.read_text())
        if saved['definition'] != definition:
            raise RuntimeError('Changed diagnostic definition')
    else:
        save_json(protocol, dict(definition=definition, frozen_utc=datetime.now(timezone.utc).isoformat()))
    if (OUT / 'complete.json').exists():
        print('Validated unchanged definition; completed diagnostic retained', flush=True)
        return
    populations = defaultdict(list)
    inputs = {}
    for cohort in ['public', 'codenet']:
        path = ROOT / f'data/processed/{cohort}/records.parquet'
        inputs[cohort] = digest(path)
        for r in pq.read_table(path, columns=['sample_id', 'dataset_id', 'problem_id', 'language']).to_pylist():
            populations[(r['language'], r['dataset_id'], r['problem_id'])].append(r['sample_id'])
    selected = []
    for language in sorted({key[0] for key in populations}):
        keys = sorted([key for key, ids in populations.items() if key[0] == language and len(ids) >= 2],
                      key=lambda key: rank(json.dumps(key)))[:50]
        for key in keys:
            members = sorted(populations[key], key=rank)[:20]
            selected.append((key, members))
    save_json(OUT / 'selection.json', dict(inputs=inputs, groups=[dict(language=k[0], dataset=k[1], task=k[2], sample_ids=v) for k, v in selected]))
    database = ROOT / 'cache/master_20261221/near_duplicates/scan.sqlite'
    db = sqlite3.connect(f'file:{database}?mode=ro', uri=True)
    needed = {sample for _, ids in selected for sample in ids}
    positions = {sample: index for index, sample in db.execute('SELECT id,sample FROM programs') if sample in needed}
    counts = defaultdict(lambda: dict(exact_positive_pairs=0, candidate_positive_pairs=0, checked_pairs=0, groups=0))
    positives = []
    for key, ids in selected:
        programs = []
        for sample in ids:
            row = db.execute('SELECT signature,tokens FROM programs WHERE id=?', (positions[sample],)).fetchone()
            if row is None:
                raise RuntimeError('Selected identity absent from frozen token index')
            tokens = json.loads(zlib.decompress(row[1]))
            shingles = {tuple(tokens[j:j + 5]) for j in range(max(0, len(tokens) - 4))}
            programs.append((sample, np.frombuffer(row[0], dtype=np.uint32).reshape(32, 4), shingles))
        for threshold in [.8, .9, .95]:
            counts[key[0], threshold]['groups'] += 1
        for left, right in itertools.combinations(programs, 2):
            if not left[2] or not right[2]:
                continue
            union = len(left[2] | right[2])
            similarity = len(left[2] & right[2]) / union
            candidate = bool(np.any(np.all(left[1] == right[1], axis=1)))
            for threshold in [.8, .9, .95]:
                counter = counts[key[0], threshold]
                counter['checked_pairs'] += 1
                if similarity >= threshold:
                    counter['exact_positive_pairs'] += 1
                    counter['candidate_positive_pairs'] += int(candidate)
            if similarity >= .8:
                positives.append(dict(language=key[0], dataset=key[1], task=key[2],
                                      left=left[0], right=right[0], jaccard=similarity, candidate=candidate))
        print(f'Exact subset checked: {key}', flush=True)
    rows = []
    for (language, threshold), values in sorted(counts.items()):
        positive, recovered = values['exact_positive_pairs'], values['candidate_positive_pairs']
        rows.append(dict(language=language, threshold=threshold, **values,
                         recall=recovered / positive if positive else None))
    save_csv(OUT / 'recall.csv', rows)
    save_csv(OUT / 'positive_pairs.csv', positives,
             ['language', 'dataset', 'task', 'left', 'right', 'jaccard', 'candidate'])
    save_json(OUT / 'complete.json', dict(status='Completed', definition=definition,
              groups=len(selected), positive_pairs=len(positives),
              completed_utc=datetime.now(timezone.utc).isoformat(),
              limitation='Task-enriched closed subsets; pair dependence; no proof of exhaustive corpus-wide recall; short sources excluded'))


if __name__ == '__main__':
    main()
