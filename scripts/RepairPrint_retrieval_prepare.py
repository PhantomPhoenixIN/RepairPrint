"""Select demonstrations under explicitly distinct evidence settings."""
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import logging
from pathlib import Path
import time

import numpy as np
import pyarrow.parquet as pq
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, normalize
from repairprint.representation import FAMILIES
from master_research_audit import digest, save_csv, save_json

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/master_20261221/07_retrieval/action_v4_v2'
CACHE = ROOT / 'cache/master_20261221/retrieval_action_v4_v2'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    lock = (CACHE / 'prepare.lock').open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    protocol = ROOT / 'research_execution/20261221/07_retrieval/retrieval_action_protocol_v2.json'
    if digest(protocol) != protocol.with_suffix('.sha256').read_text().split()[0]:
        raise RuntimeError('Changed frozen retrieval protocol')
    old_cache = ROOT / 'cache/master_20261221/prompt_content_v4'
    old_preparation = ROOT / 'results/master_20261221/08_program_repair/prompt_content_v4/preparation/complete.json'
    previous = json.loads(old_preparation.read_text())
    if previous['status'] != 'Completed' or previous['queries_sha256'] != digest(old_cache / 'queries.json'):
        raise RuntimeError('Invalid original eligible population')
    identity = dict(protocol_sha256=digest(protocol), implementation_sha256=digest(__file__),
                    original_preparation_sha256=digest(old_preparation),
                    components_sha256=digest(ROOT / 'results/master_20261221/03_data_integrity/near_duplicates/components_0.80.csv'),
                    records_sha256=digest(ROOT / 'data/processed/public/records.parquet'),
                    features_sha256=digest(ROOT / 'data/processed_v4/public/features.parquet'),
                    embeddings_sha256=digest(ROOT / 'cache/embeddings/master_20261221/qwen_decoder_512_v2/public/complete.json'))
    marker = OUT / 'preparation.complete.json'
    if marker.exists():
        saved = json.loads(marker.read_text())
        if saved['identity'] != identity or digest(CACHE / 'queries.json') != saved['queries_sha256']:
            raise RuntimeError('Changed preparation input')
        return
    start = time.monotonic()
    logging.basicConfig(level=logging.INFO)
    records = pq.read_table(ROOT / 'data/processed/public/records.parquet').to_pylist()
    by_id = {r['sample_id']: r for r in records}
    features = {r['sample_id']: r for r in pq.read_table(ROOT / 'data/processed_v4/public/features.parquet').to_pylist()}
    archive = sorted([r for r in records if r['dataset_id'] == 'debugbench' and r['fixed_code']
                      and r['buggy_code'] != r['fixed_code'] and len(r['fixed_code']) + len(r['buggy_code']) < 12000],
                     key=lambda r: r['sample_id'])
    import csv
    with (ROOT / 'results/master_20261221/03_data_integrity/near_duplicates/components_0.80.csv').open() as handle:
        components = {r['sample_id']: r['augmented_component'] for r in csv.DictReader(handle)}
    old_queries = json.loads((old_cache / 'queries.json').read_text())
    embeddings = {}
    for path in sorted((ROOT / 'cache/embeddings/master_20261221/qwen_decoder_512_v2/public').glob('[0-9]*.parquet')):
        for r in pq.read_table(path, columns=['sample_id', 'embedding']).to_pylist():
            embeddings[r['sample_id']] = r['embedding']
    names = list(FAMILIES)
    def values(record, key):
        return [np.nan if features[record['sample_id']][key][name] is None else features[record['sample_id']][key][name] for name in names]
    systems = {}
    for method, transform, texts in [
        ('token_pair', TfidfVectorizer(analyzer=lambda x: x, min_df=2, max_features=30000, sublinear_tf=True), [features[r['sample_id']]['tokens'] for r in archive]),
        ('character_pair', TfidfVectorizer(analyzer='char', ngram_range=(3, 5), min_df=2, max_features=30000, sublinear_tf=True), [r['buggy_code'] for r in archive]),
        ('specification_pair', TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=15000), [r['specification'] or '' for r in archive])]:
        systems[method] = transform, transform.fit_transform(texts)
    imputer = SimpleImputer(strategy='median', keep_empty_features=True)
    scale = StandardScaler()
    delta = normalize(scale.fit_transform(imputer.fit_transform([values(r, 'delta') for r in archive])))
    count_imputer = SimpleImputer(strategy='median', keep_empty_features=True)
    count_scale = StandardScaler()
    normalized_counts = normalize(count_scale.fit_transform(count_imputer.fit_transform([values(r, 'normalized') for r in archive])))
    decoder = np.asarray([embeddings[r['sample_id']] for r in archive])
    if not np.isfinite(decoder).all() or not np.allclose(np.linalg.norm(decoder,axis=1),1,atol=1e-5):raise RuntimeError("Non-finite/non-unit decoder archive; retrieval forbidden")
    if not all(np.isfinite(embeddings[q["sample_id"]]).all() for q in old_queries):raise RuntimeError("Non-finite decoder query; retrieval forbidden")
    queries, selected = [], []
    for query in old_queries:
        target = by_id[query['sample_id']]
        aliases = {target[key] for key in ['source_hash', 'fixed_hash', 'normalized_source_hash'] if target[key]}
        eligible = np.asarray([i for i, row in enumerate(archive)
            if row['language'] != target['language'] and row['problem_id'] != target['problem_id']
            and row['split_group_id'] != target['split_group_id']
            and components[row['sample_id']] != components[target['sample_id']]
            and not aliases.intersection({row[key] for key in ['source_hash', 'fixed_hash', 'normalized_source_hash'] if row[key]})])
        if len(eligible) == 0:
            raise RuntimeError('No eligible archive candidates')
        choices = {}
        candidates = dict(random_pair=min(eligible, key=lambda i: hashlib.sha256((target['sample_id'] + ':' + archive[i]['sample_id']).encode()).digest()))
        scores = {}
        for method, (transform, design) in systems.items():
            text = features[target['sample_id']]['tokens'] if method == 'token_pair' else target['buggy_code'] if method == 'character_pair' else target['specification'] or ''
            vector = transform.transform([text])
            scores[method] = (design @ vector.T).toarray().ravel()
        scores['decoder_pair'] = decoder @ np.asarray(embeddings[target['sample_id']])
        count_query = normalize(count_scale.transform(count_imputer.transform([values(target, 'normalized')])))[0]
        scores['normalized_pair'] = normalized_counts @ count_query
        query_delta = normalize(scale.transform(imputer.transform([values(target, 'delta')])))[0]
        scores['privileged_delta_pair'] = delta @ query_delta
        for method, score in scores.items():
            candidates[method] = int(eligible[np.argmax(score[eligible])])
        for method, position in candidates.items():
            row = archive[position]
            evidence = 'Source plus true correction; privileged nondeployable' if method == 'privileged_delta_pair' else 'Task specification' if method == 'specification_pair' else 'Source only'
            choices[method] = dict(sample_id=row['sample_id'], buggy=row['buggy_code'], fixed=row['fixed_code'],
                                   language=row['language'], evidence=evidence, eligible_under_augmented_audit=True)
            selected.append(dict(query=target['sample_id'], method=method, example=row['sample_id'], language=target['language'],
                                 example_language=row['language'], cosine=None if method == 'random_pair' else float(scores[method][position]),
                                 eligible_archive=len(eligible), evidence=evidence))
        queries.append(dict(sample_id=target['sample_id'], language=target['language'], specification=query['specification'],
                            buggy=query['buggy'], examples=choices,
                            historical_example=query['example'],
                            baseline_candidate_path=str((old_cache / 'candidates' / f"{target['sample_id'].replace('/', '_')}.parquet").relative_to(ROOT))))
    changed = [q['sample_id'] for q in queries if q['examples']['normalized_pair']['sample_id'] != q['historical_example']]
    save_json(CACHE / 'queries.json', queries)
    save_json(CACHE / 'pilot_ids.json', json.loads((old_cache / 'pilot_ids.json').read_text()))
    save_csv(OUT / 'selection.csv', selected)
    save_json(OUT / 'historical_selection_changes.json', dict(queries=changed,
              action='New source-count arm uses same strengthened candidate pool as all other arms; regenerate when rendered prompt differs'))
    save_json(marker, dict(status='Completed', identity=identity, queries=len(queries), changed_normalized_examples=len(changed),
              queries_sha256=digest(CACHE / 'queries.json'), pilot_sha256=digest(CACHE / 'pilot_ids.json'),
              wall_seconds=time.monotonic() - start, completed_utc=datetime.now(timezone.utc).isoformat()))


if __name__ == '__main__':
    main()
