"""Exploratory paired task-cluster bootstrap for completed controlled probes.

Outer partitions overlap. They are reported separately, never treated as five
independent observations in a t-test. All intervals concern the observed grouped
test population and do not quantify unknown pretraining contamination.
"""
from datetime import datetime, timezone
from collections import Counter
import fcntl
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from master_research_audit import digest, save_csv, save_json

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/master_20261221/14_statistics/controlled_cluster_bootstrap_v3'
REFERENCES = ['token_tfidf', 'char_tfidf', 'qwen_decoder', 'coderank512', 'coderank8192']


def macro(counts):
    """Macro-F1 on the fixed native label set, including absent-class zeros."""
    diagonal = np.diagonal(counts, axis1=-2, axis2=-1)
    denominator = counts.sum(axis=-2) + counts.sum(axis=-1)
    return np.divide(2 * diagonal, denominator, out=np.zeros_like(diagonal, dtype=float),
                     where=denominator != 0).mean(axis=-1)


def tensor(records, labels, groups):
    lookup = {label: i for i, label in enumerate(labels)}
    group_index = {group: i for i, group in enumerate(groups)}
    counts = np.zeros((len(groups), len(labels), len(labels)), dtype=np.int64)
    for row in records:
        counts[group_index[row['group']], lookup[row['label']], lookup[row['prediction']]] += 1
    return counts


def settings():
    base = ROOT / 'results/master_20261221/05_classification'
    for dataset in ['debugbench', 'codenet']:
        yield dataset, 'original', 'all', base / f'controlled/{dataset}/all'
        for threshold in ['0.80', '0.90', '0.95']:
            yield dataset, threshold, 'all', base / f'controlled_sensitivity/{threshold}/{dataset}/all'
    for subset in ['parsable', 'no_syntax', 'single', 'logic_focused']:
        yield 'debugbench', 'original', subset, base / f'controlled/debugbench/{subset}'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lock = (OUT / 'run.lock').open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    config = dict(source_sha256=digest(__file__), draws=10000, seed=3407,
                  decoder_validity='All v1 decoder contrasts excluded; use finite-gated v2 predictions only, paired by exact sample/group/label identities',
                  primary='normalized45', references=REFERENCES, seeds=[42, 123, 2026, 3407, 7777],
                  resampling='Paired multinomial resampling of held-out task components within each fixed partition',
                  multiplicity='Pointwise 95% intervals plus Bonferroni percentile intervals for five reference comparisons within each fixed setting/partition; no global claim across settings or seeds',
                  family_size=5, analysis='Exploratory; outcomes partly observed before this analysis specification',
                  caveat='Bootstrap coverage is approximate; no p-value or confirmatory claim; settings and overlapping partitions must not be searched for significance')
    protocol = OUT / 'definition.json'
    if protocol.exists():
        if json.loads(protocol.read_text())['configuration'] != config:
            raise RuntimeError('Changed statistical definition')
    else:
        save_json(protocol, dict(configuration=config, frozen_utc=datetime.now(timezone.utc).isoformat()))
    results = []
    for dataset, grouping, subset, folder in settings():
        if not (folder / 'complete.json').exists():
            continue
        parent = json.loads((folder / 'complete.json').read_text())
        if parent['status'] != 'Completed':
            continue
        for seed in config['seeds']:
            for reference in REFERENCES:
                if reference.startswith("coderank") and (grouping!="original" or subset!="all"):continue
                methods = ['normalized45', "coderank" if reference.startswith("coderank") else reference]
                corrected = Path(str(folder).replace('/controlled/', '/controlled_finite/').replace('/controlled_sensitivity/', '/controlled_sensitivity_finite/'))
                comparison_folder=corrected if reference=='qwen_decoder' else ROOT/f'results/master_20261221/05_classification/controlled_coderank/{reference.removeprefix("coderank")}/{dataset}/{subset}' if reference.startswith('coderank') else folder
                folders = [folder, comparison_folder]
                markers = [directory / f'{seed}_{method}.json' for directory, method in zip(folders, methods)]
                if not all(path.exists() for path in markers):
                    continue  # Focused threshold sensitivity need not include character TF-IDF.
                receipts = [json.loads(path.read_text()) for path in markers]
                paths = [directory / f'{seed}_{method}.parquet' for directory, method in zip(folders, methods)]
                for path, receipt in zip(paths, receipts):
                    if digest(path) != receipt['prediction_sha256']:
                        raise RuntimeError('Changed prediction artifact')
                identity = dict(paths=[str(p.relative_to(ROOT)) for p in paths],
                                hashes=[r['prediction_sha256'] for r in receipts], configuration=config)
                output = OUT / f'{dataset}_{grouping}_{subset}_{seed}_{reference}.json'
                if output.exists():
                    old = json.loads(output.read_text())
                    if old['identity'] != identity:
                        raise RuntimeError('Changed completed statistical input')
                    results.append(old['result'])
                    continue
                records = [sorted(pq.read_table(path).to_pylist(), key=lambda r: r['sample_id']) for path in paths]
                signature = lambda rows: [(r['sample_id'], r['group'], r['label']) for r in rows]
                if signature(records[0]) != signature(records[1]):
                    raise RuntimeError('Unpaired comparison populations')
                labels = receipts[0]['labels']
                if labels != receipts[1]['labels']:
                    raise RuntimeError('Different target label sets')
                groups = sorted({r['group'] for r in records[0]})
                counts = [tensor(rows, labels, groups) for rows in records]
                sizes = np.asarray(list(Counter(r['group'] for r in records[0]).values()))
                rng = np.random.default_rng(3407 + seed)
                differences = []
                for begin in range(0, 10000, 250):
                    weights = rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups)), size=min(250, 10000 - begin))
                    scores = [macro((weights @ count.reshape(len(groups), -1)).reshape(-1, len(labels), len(labels))) for count in counts]
                    differences.extend((scores[0] - scores[1]).tolist())
                low, high = np.quantile(differences, [.025, .975])
                adjusted_low, adjusted_high = np.quantile(differences, [.05 / (2 * 5), 1 - .05 / (2 * 5)])
                point = float(macro(counts[0].sum(0)) - macro(counts[1].sum(0)))
                recorded = receipts[0]['metrics']['macro_f1'] - receipts[1]['metrics']['macro_f1']
                if not np.isclose(point, recorded, rtol=0, atol=1e-12):
                    raise RuntimeError('Confusion counts do not replay recorded endpoint')
                result = dict(dataset=dataset, grouping=grouping, subset=subset, seed=seed,
                              method='normalized45', reference=reference, delta_macro_f1=point,
                              lower95=float(low), upper95=float(high),
                              bonferroni_lower=float(adjusted_low), bonferroni_upper=float(adjusted_high),
                              test_records=len(records[0]), task_components=len(groups),
                              largest_test_component=int(sizes.max()), draws=10000, family_size=5)
                save_json(output, dict(status='Completed', identity=identity, result=result))
                results.append(result)
                print(f'Paired bootstrap {dataset} {grouping} {subset} {seed} {reference}', flush=True)
    save_csv(OUT / 'available_contrasts.csv', results)
    save_json(OUT / 'snapshot.json', dict(status='Completed', scope='Available completed contrasts only; not entire statistical agenda',
              contrasts=len(results), configuration=config, updated_utc=datetime.now(timezone.utc).isoformat()))


if __name__ == '__main__':
    main()
