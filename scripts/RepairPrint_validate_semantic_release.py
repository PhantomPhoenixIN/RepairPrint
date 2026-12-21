"""Replay controlled-case identities, vectors, witnesses and exact source aliases.

This is artifact consistency validation, not a new independent execution or human
annotation. Original execution files remain unchanged.
"""
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
from RepairPrint_semantic_witnesses import fixture, variants, expected, DOMAIN
from repairprint.representation_v4 import extract
from master_research_audit import digest, save_json

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/master_20261221/13_robustness/semantic_witnesses_v1'


def main():
    configuration = json.loads((OUT / 'definition.json').read_text())['configuration']
    if configuration['implementation_sha256'] != digest(ROOT / 'scripts/RepairPrint_semantic_witnesses.py'):
        raise RuntimeError('Executed generator changed; use its frozen snapshot')
    rows = json.loads((OUT / 'full/per_transformation.json').read_text())
    seen, aliases = set(), defaultdict(list)
    for row in rows:
        language, family, k = row['language'], row['family'], row['template']
        identity = (language, family, k, row['transformation'])
        if identity in seen:
            raise RuntimeError('Duplicate variant identity')
        seen.add(identity)
        canonical = fixture(language, family, k)
        candidates = {name: source for name, kind, source in variants(canonical, language, family, k)}
        fragment = candidates[row['transformation']]
        observed_source = 'class RepairPrintSubject {\n' + fragment + '\n}\n' if language == 'java' else fragment
        checksum = hashlib.sha256(observed_source.encode()).hexdigest()
        if checksum != row['source_sha256']:
            raise RuntimeError('Reconstructed source differs')
        values = extract(observed_source, language)[0]
        if values != row['values']:
            raise RuntimeError('Saved feature vector does not replay')
        target = [expected(family, k, x, y) for x, y in DOMAIN]
        if row['execution_status'] != 'Completed' or len(row['outputs']) != 49:
            raise RuntimeError('Incomplete behavioral witness')
        mismatch = [i for i, pair in enumerate(zip(target, row['outputs'])) if pair[0] != pair[1]]
        if bool(mismatch) != (row['kind'] == 'defect_inducing') or len(mismatch) != row['differing_inputs']:
            raise RuntimeError('Transformation behavior is mislabeled')
        wrap = lambda s: 'class RepairPrintSubject {\n' + s + '\n}\n' if language == 'java' else s
        baseline = extract(wrap(canonical), language)[0]
        if row['vector_equal'] != (baseline == values):
            raise RuntimeError('Vector equality does not replay')
        aliases[language, checksum].append(observed_source)
    expected_total = sum(len(list(variants(fixture(language, family, k), language, family, k)))
        for language in configuration['languages'] for family in configuration['families'] for k in configuration['templates'])
    if len(rows) != expected_total:
        raise RuntimeError('Missing controlled variants')
    for group in aliases.values():
        if len(set(group)) != 1:
            raise RuntimeError('Digest grouping does not match exact source bytes')
    manifest = {str(path.relative_to(OUT)): digest(path) for path in sorted(OUT.rglob('*'))
                if path.is_file() and path.suffix in ['.json', '.csv'] and path.name != 'release_consistency.json'}
    save_json(OUT / 'release_consistency.json', dict(status='Completed', variants=len(rows),
        exact_source_groups=len(aliases), implementation_sha256=digest(__file__), output_sha256=manifest,
        scope='Identity, exact byte alias, feature-vector and saved-output consistency replay; no new compiler execution or independent annotation'))
    print(f'Replayed {len(rows)} controlled variants and exact source byte aliases', flush=True)


if __name__ == '__main__':
    main()
