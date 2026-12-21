"""Exploratory witness-budget separation of controlled source-vector collisions.

The exhaustive 49-input endpoint is an eligibility consequence, not independent
evidence of repair correctness. Smaller subsets are fixed before projection and
never selected from observed failures.
"""
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from master_research_audit import digest, save_csv, save_json

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/master_20261221/12_information_loss/controlled_witness_budget_v1'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    config = dict(source_sha256=digest(__file__), budgets=[1, 2, 4, 8, 16, 32, 49],
                  seeds=[42, 123, 2026, 3407, 7777],
                  choice='Fixed SHA-256 ranking of all contract inputs per seed, independent of observed outputs',
                  endpoints='Witness-output and source-plus-witness separation of all defect pairs and of exact source-vector collision pairs',
                  limitation='Exploratory synthetic finite-domain study; exhaustive endpoint guaranteed by eligibility. Not an efficacy ranking, prevalence estimate or universal evidence hierarchy')
    protocol = OUT / 'definition.json'
    if protocol.exists() and json.loads(protocol.read_text())['configuration'] != config:
        raise RuntimeError('Changed witness-budget definition')
    if not protocol.exists():
        save_json(protocol, dict(configuration=config, frozen_utc=datetime.now(timezone.utc).isoformat()))
    study = ROOT / 'results/master_20261221/13_robustness/semantic_witnesses_v1'
    complete = study / 'full.complete.json'
    if not complete.exists() or json.loads(complete.read_text()).get('status') != 'Completed':
        raise RuntimeError('Full verified finite-domain witness study has not completed')
    source = study / 'full/per_transformation.json'
    original = json.loads(source.read_text())
    by_case = defaultdict(dict)
    for row in original:
        if not row['verified']:
            raise RuntimeError('Unverified transformation in completed input')
        by_case[row['language'], row['family'], row['template']][row['kind'] if row['kind'] != 'preserving' else row['transformation']] = row
    contract = json.loads((study / 'definition.json').read_text())['configuration']['domain']
    selection = {seed: sorted(range(len(contract)), key=lambda i: hashlib.sha256(f'witness_budget_v1:{seed}:{contract[i]}'.encode()).digest()) for seed in config['seeds']}
    save_json(OUT / 'witness_selections.json', {str(seed): [contract[i] for i in order] for seed, order in selection.items()})
    results = []
    for (language, family, template), case in sorted(by_case.items()):
        canonical, changed = case['canonical'], case['defect_inducing']
        for seed, order in selection.items():
            for budget in config['budgets']:
                inputs = order[:budget]
                separated = any(canonical['outputs'][i] != changed['outputs'][i] for i in inputs)
                results.append(dict(language=language, family=family, template=template, seed=seed, budget=budget,
                                    source_separated=not changed['vector_equal'], witness_separated=separated,
                                    source_plus_witness_separated=separated or not changed['vector_equal'],
                                    source_collision=changed['vector_equal']))
    save_csv(OUT / 'per_pair.csv', results)
    summaries = []
    for language, budget in sorted({(r['language'], r['budget']) for r in results}):
        rows = [r for r in results if r['language'] == language and r['budget'] == budget]
        collided = [r for r in rows if r['source_collision']]
        summaries.append(dict(language=language, budget=budget, pair_seed_observations=len(rows), unique_pairs=len(rows)//5,
            source_sensitivity=sum(r['source_separated'] for r in rows)/len(rows),
            witness_sensitivity=sum(r['witness_separated'] for r in rows)/len(rows),
            source_plus_witness_sensitivity=sum(r['source_plus_witness_separated'] for r in rows)/len(rows),
            source_collision_pairs=len(collided)//5,
            collision_separation_rate=sum(r['witness_separated'] for r in collided)/len(collided) if collided else None))
    save_csv(OUT / 'summary.csv', summaries)
    save_json(OUT / 'complete.json', dict(status='Completed', configuration=config, unique_pairs=len(by_case),
              source_sha256=digest(source), completed_utc=datetime.now(timezone.utc).isoformat(),
              scope='Conditional controlled collision separation; source-plus-observed-outputs extension, not a redefinition of RepairPrint-70'))


if __name__ == '__main__':
    main()
