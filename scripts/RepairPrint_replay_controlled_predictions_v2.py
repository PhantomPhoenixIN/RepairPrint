"""Independent metric arithmetic from released per-example controlled outputs."""
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, matthews_corrcoef, precision_score, recall_score
from master_research_audit import digest, save_csv, save_json

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/master_20261221/01_audit/controlled_prediction_replay_v2'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    base = ROOT / 'results/master_20261221/05_classification'
    results, excluded = [], []
    for family in ['controlled', 'controlled_sensitivity', 'controlled_finite', 'controlled_sensitivity_finite', 'controlled_coderank']:
        for marker in sorted((base / family).rglob('*.json')):
            if not marker.with_suffix('.parquet').exists():
                continue
            receipt = json.loads(marker.read_text())
            if 'metrics' not in receipt or 'prediction_sha256' not in receipt:
                continue
            if receipt['metrics']['method'] == 'qwen_decoder' and family in ['controlled', 'controlled_sensitivity']:
                excluded.append(dict(marker=str(marker.relative_to(ROOT)), reason='Decoder-v1 non-finite inputs invalidate model-effectiveness interpretation'))
                continue
            path = marker.with_suffix('.parquet')
            if digest(path) != receipt['prediction_sha256']:
                raise RuntimeError('Changed prediction checkpoint')
            records = pq.read_table(path).to_pylist()
            if len(records) != receipt['metrics']['n_test'] or len({r['sample_id'] for r in records}) != len(records):
                raise RuntimeError('Changed test population or duplicate predictions')
            truth, predicted = [r['label'] for r in records], [r['prediction'] for r in records]
            labels = receipt['labels']
            computed = dict(macro_f1=f1_score(truth, predicted, labels=labels, average='macro', zero_division=0),
                            weighted_f1=f1_score(truth, predicted, average='weighted', zero_division=0),
                            accuracy=accuracy_score(truth, predicted), balanced_accuracy=balanced_accuracy_score(truth, predicted),
                            mcc=matthews_corrcoef(truth, predicted),
                            macro_precision=precision_score(truth, predicted, labels=labels, average='macro', zero_division=0),
                            macro_recall=recall_score(truth, predicted, labels=labels, average='macro', zero_division=0))
            maximum = max(abs(value - receipt['metrics'][key]) for key, value in computed.items())
            if maximum > 1e-12:
                raise RuntimeError(f'Metric replay disagreement: {marker} {maximum}')
            results.append(dict(marker=str(marker.relative_to(ROOT)), sha256=digest(marker), examples=len(records),
                                metric_count=len(computed), max_absolute_difference=maximum))
    save_csv(OUT / 'verified_fits.csv', results)
    save_csv(OUT / 'excluded_decoder_v1.csv', excluded, ['marker', 'reason'])
    save_json(OUT / 'snapshot.json', dict(status='Completed', fits=len(results), metric_values=sum(r['metric_count'] for r in results),
              excluded_invalid_decoder_fits=len(excluded), max_absolute_difference=max((r['max_absolute_difference'] for r in results), default=0),
              implementation_sha256=digest(__file__), completed_utc=datetime.now(timezone.utc).isoformat(),
              scope='Available checkpoint arithmetic only; no claim all planned classifier fits completed or all experimental interpretations verified'))
    print(f'Replayed {len(results)} fits; excluded {len(excluded)} invalid decoder-v1 endpoints', flush=True)


if __name__ == '__main__':
    main()
