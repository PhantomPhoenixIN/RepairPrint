"""Identical controlled source with correctness conditional on task obligations."""
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import itertools
import json
from pathlib import Path

from master_research_audit import digest, save_csv, save_json

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/master_20261221/12_information_loss/source_contract_conflicts_v2'


def checksum(value):
    return hashlib.sha256(json.dumps(value, separators=(',', ':')).encode()).hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    source = ROOT / 'results/master_20261221/13_robustness/semantic_witnesses_v1/full/per_transformation.json'
    definition = dict(source_sha256=digest(__file__), input_sha256=digest(source),
        purpose='Constructed target-conditional correctness, distinct from representation-specific information loss',
        rule='Exact programming language plus extracted-source SHA-256; same observed finite-domain outputs; distinct task expectations and correctness roles',
        scope='Exploratory controlled examples only; no prevalence estimate or arbitrary real-world mechanism labels')
    protocol = OUT / 'definition.json'
    if protocol.exists() and json.loads(protocol.read_text())['definition'] != definition:
        raise RuntimeError('Changed source/contract analysis')
    if not protocol.exists():
        save_json(protocol, dict(definition=definition, frozen_utc=datetime.now(timezone.utc).isoformat()))
    rows = json.loads(source.read_text())
    if not all(r['verified'] for r in rows):
        raise RuntimeError('Unverified input witness')
    target = {(r['language'], r['family'], r['template']): r['outputs'] for r in rows if r['kind'] == 'canonical'}
    by_source = defaultdict(list)
    for row in rows:
        by_source[row['language'], row['source_sha256']].append(row)
    conflicts = []
    for (language, source_sha), group in sorted(by_source.items()):
        if len({checksum(r['outputs']) for r in group}) != 1:
            raise RuntimeError('Identical source has inconsistent finite-domain behavior; investigate before interpreting')
        for a, b in itertools.combinations(group, 2):
            expected_a = target[a['language'], a['family'], a['template']]
            expected_b = target[b['language'], b['family'], b['template']]
            correct_a, correct_b = a['outputs'] == expected_a, b['outputs'] == expected_b
            if correct_a == correct_b:
                continue
            good, bad = (a, b) if correct_a else (b, a)
            correct = target[good['language'], good['family'], good['template']]
            incorrect = target[bad['language'], bad['family'], bad['template']]
            witness = next(i for i, (x, y) in enumerate(zip(correct, incorrect)) if x != y)
            contract = json.loads((ROOT / 'results/master_20261221/13_robustness/semantic_witnesses_v1/definition.json').read_text())['configuration']['domain']
            conflicts.append(dict(source_sha256=source_sha, language=a['language'],
                correct_case=f"{good['family']}:{good['template']}:{good['transformation']}",
                incorrect_case=f"{bad['family']}:{bad['template']}:{bad['transformation']}",
                x=contract[witness][0], y=contract[witness][1], observed=good['outputs'][witness],
                expected_correct=correct[witness], expected_incorrect=incorrect[witness],
                observed_outputs_sha256=checksum(good['outputs'])))
    save_csv(OUT / 'conflicts.csv', conflicts,
             ['source_sha256', 'language', 'correct_case', 'incorrect_case', 'x', 'y', 'observed', 'expected_correct', 'expected_incorrect', 'observed_outputs_sha256'])
    save_json(OUT / 'complete.json', dict(status='Completed', definition=definition,
        source_groups_with_conflicting_correctness=len({(r['language'],r['source_sha256']) for r in conflicts}), pairs=len(conflicts),
        completed_utc=datetime.now(timezone.utc).isoformat(),
        supported_claim='For these constructed tasks, even identical complete source has different correctness under different task obligations; source-only correctness is not identifiable without the target condition',
        limitation='This is an existence witness under explicit finite contracts, not a general empirical error rate'))
    print(f'Identical-source conflicting-correctness groups: {len({(r["language"],r["source_sha256"]) for r in conflicts})}', flush=True)


if __name__ == '__main__':
    main()
