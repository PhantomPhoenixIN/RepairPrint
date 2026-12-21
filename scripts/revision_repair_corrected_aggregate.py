"""Merge only sandbox-graded, selection-affected repair arms into frozen cohorts."""
import csv
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq

from repairprint.data import parquet
from repairprint.experiments import save
from repairprint.repair_score import aggregate

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'results/revision_v2/repair_corrected'
SELECTION = ROOT / 'results/revision_v2/repair_selection_corrected'
FEATURES = ROOT / 'data/processed_v2/public/features.parquet'
SETUPS = {
    'python_qwen': ('qwen', ROOT / 'results/repair', ['none', 'random', 'lexical', 'neural', 'normalized', 'hybrid']),
    'multilingual_qwen': ('qwen', ROOT / 'results/revision_v2/repair_multilingual', ['none', 'random', 'lexical', 'neural', 'normalized', 'hybrid']),
    'python_deepseek': ('deepseek', ROOT / 'results/revision_v2/repair_deepseek', ['none', 'random', 'lexical', 'neural', 'normalized', 'hybrid']),
    'prompt_ablation': ('qwen', ROOT / 'results/revision_v2/prompt_ablation',
                        ['none', 'neutral_length', 'normalized_pair', 'buggy_only', 'fixed_only', 'diff_only', 'observations_only']),
}


def read_selection(name, method):
    file = SELECTION / ('per_query.csv' if method == 'normalized' else 'hybrid_per_query.csv')
    with file.open(newline='') as handle:
        rows = list(csv.DictReader(handle))
    return {r['sample_id']: r['v2_example'] for r in rows
            if r['cohort'] == name and int(r['changed'])}


def graded(model, sample, method):
    directory = BASE / model / sample.replace('/', '_')
    if method in {'hybrid', 'ablation'}:
        directory /= method
    receipt = json.loads((directory / 'receipt.json').read_text())
    file = directory / 'grades.parquet'
    candidate = ROOT / receipt['candidate_file']
    if hashlib.sha256(candidate.read_bytes()).hexdigest() != receipt['candidate_sha256']:
        raise AssertionError(f'candidate digest mismatch: {candidate}')
    if hashlib.sha256(file.read_bytes()).hexdigest() != receipt['grades_sha256']:
        raise AssertionError(f'grade digest mismatch: {file}')
    rows = pq.read_table(file).to_pylist()
    if (len(rows) != receipt['candidates'] or {r['sample_id'] for r in rows} != {sample}
            or {r['candidate_file_sha256'] for r in rows} != {receipt['candidate_sha256']}):
        raise AssertionError(f'grade identity mismatch: {file}')
    return rows, receipt


def run():
    feature_sha = hashlib.sha256(FEATURES.read_bytes()).hexdigest()
    output = {}
    for name, (model, source, methods) in SETUPS.items():
        old = pq.read_table(source / 'predictions.parquet').to_pylist()
        mapping = {(r['sample_id'], r['method'], r['sample']): r for r in old}
        expected = {}
        if name == 'prompt_ablation':
            expected['humanevalfix/Python/162'] = set(methods) - {'none'}
        else:
            for method in ('normalized', 'hybrid'):
                for sample in read_selection(name, method):
                    expected.setdefault(sample, set()).add(method)
        replacements, receipts = {}, []
        for sample, changed_methods in sorted(expected.items()):
            for method in sorted(changed_methods):
                rows, receipt = graded(model, sample, 'ablation' if name == 'prompt_ablation' else method)
                receipts.append(receipt)
                for row in rows:
                    if row['method'] not in changed_methods:
                        continue
                    key = (row['sample_id'], row['method'], row['sample'])
                    if key not in mapping or (row['method'] != 'neutral_length' and
                                              row['example'] == mapping[key]['example']):
                        raise AssertionError(f'selection was not changed: {key}')
                    if row['method'] != 'neutral_length':
                        chosen = (read_selection(name, row['method'])[sample]
                                  if name != 'prompt_ablation' else read_selection('python_qwen', 'normalized')[sample])
                        if row['example'] != chosen:
                            raise AssertionError(f'corrected example mismatch: {key}')
                    replacements[key] = row
        intended = {(s, m, n) for s, ms in expected.items() for m in ms for n in range(5)}
        if set(replacements) != intended:
            raise AssertionError(f'incomplete corrected candidates: {name}, {len(replacements)}/{len(intended)}')
        merged = [replacements.get((r['sample_id'], r['method'], r['sample']), r) for r in old]
        if len({(r['sample_id'], r['method'], r['sample']) for r in merged}) != len(merged):
            raise AssertionError('duplicate candidates')
        task, stats, effects = aggregate(merged, methods, 5,
                                          'normalized_pair' if name == 'prompt_ablation' else 'normalized')
        dest = BASE / name
        dest.mkdir(parents=True, exist_ok=True)
        parquet(dest / 'predictions.parquet', merged)
        save(dest / 'per_task.csv', task)
        save(dest / 'downstream_repair_results.csv', stats)
        save(dest / 'paired_differences.csv', effects)
        with (source / 'downstream_repair_results.csv').open(newline='') as handle:
            before = {r['method']: r for r in csv.DictReader(handle)}
        deltas = {r['method']: r['pass_at_1'] - float(before[r['method']]['pass_at_1']) for r in stats}
        receipt = dict(cohort=name, extractor='v2.0-overlap-correction', feature_sha256=feature_sha,
                       frozen_source=str(source.relative_to(ROOT)), queries=len(task) // len(methods),
                       candidate_rows=len(merged), corrected_candidates=len(replacements),
                       corrected_tasks=len(expected), changed_pass_at_1=deltas,
                       grade_receipts=receipts)
        (dest / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
        output[name] = {k: receipt[k] for k in ('queries', 'corrected_candidates', 'corrected_tasks', 'changed_pass_at_1')}
    print(json.dumps(output, indent=2))


if __name__ == '__main__':
    run()
