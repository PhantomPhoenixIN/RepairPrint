"""Check exact-GPU hybrid selections against frozen caches and corrected grades."""
import csv
import json
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / 'results/revision_v2/repair_selection_corrected'
with (DIRECTORY / 'hybrid_gpu_per_query.csv').open(newline='') as handle:
    rows = list(csv.DictReader(handle))
changed = [r for r in rows if int(r['changed'])]
mismatches = [r for r in rows if not int(r['frozen_cache_replay'])]
cohort_model = {'python_qwen': 'qwen', 'multilingual_qwen': 'qwen', 'python_deepseek': 'deepseek'}
ungraded = []
for row in changed:
    sample = row['sample_id']
    model = cohort_model[row['cohort']]
    file = ROOT / 'results/revision_v2/repair_corrected' / model / sample.replace('/', '_') / 'hybrid/grades.parquet'
    if not file.exists():
        ungraded.append(dict(cohort=row['cohort'], sample_id=sample, reason='missing grades'))
        continue
    grades = pq.read_table(file, columns=['sample_id', 'method', 'sample', 'example']).to_pylist()
    if len(grades) != 5 or {g['example'] for g in grades} != {row['v2_example']}:
        ungraded.append(dict(cohort=row['cohort'], sample_id=sample, reason='wrong corrected example'))
report = dict(extractor='v2.0-overlap-correction', checked_queries=len(rows),
              changed_hybrid_selections=len(changed), frozen_gpu_replay_mismatches=mismatches,
              changed_without_matching_grades=ungraded,
              status='complete' if not mismatches and not ungraded else 'requires_followup')
(DIRECTORY / 'hybrid_gpu_reconciliation.json').write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps(report, indent=2))
if report['status'] != 'complete':
    raise AssertionError('GPU selection reconciliation needs further work')
