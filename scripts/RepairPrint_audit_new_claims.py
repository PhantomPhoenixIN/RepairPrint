"""Sentence/cell evidence links for the current exploratory manuscript additions.

Legacy TeX-block adjudication remains separate; this does not mark those older
435 units verified or impersonate external manuscript reviewers.
"""
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import re

from master_research_audit import digest, save_csv, save_json

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'research_execution/20261221/17_manuscript/new_claim_audit_v1'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    source = ROOT / 'paper/master_controlled_evidence.tex'
    identity = dict(source_sha256=digest(source), generator_sha256=digest(ROOT / 'scripts/RepairPrint_manuscript_controls.py'),
                    audit_implementation_sha256=digest(__file__))
    metadata = OUT / 'manifest.json'
    if metadata.exists() and json.loads(metadata.read_text())['identity'] != identity:
        raise RuntimeError('Draft/claim-audit changed; preserve v1 and create a new audit version')
    fields = next(csv.reader((ROOT / 'manuscript_claim_audit.csv').open()))
    rows = []
    def add(text, line, dataset, experiment, evidence, statistics, status, unit='sentence', model='Not applicable'):
        if not all((ROOT / path).exists() for path in evidence):
            raise RuntimeError('Missing linked claim evidence')
        row = {key: '' for key in fields}
        row.update(claim_id=f'MASTER_NEW_V1_{len(rows)+1:04d}', manuscript_section='Additional exploratory controls: candidate v4',
            subsection='', source_file=str(source.relative_to(ROOT)), source_line=line, exact_claim=text,
            supporting_dataset=dataset, experiment_identifier=experiment, result_artifact=';'.join(evidence),
            artifact_link_status='Paths verified; scope reviewed internally', extractor_version='candidate v4.0-java-float-type-correction',
            model_version=model, statistical_support=statistics, verification_status=status, unit=unit,
            required_corrective_action='Retain exploratory, finite-population and version qualifications; external review remains pending')
        rows.append(row)
    table_methods = ['prior','surface','language','validity','missingness','normalized45','normalized70','token_tfidf','char_tfidf','raw_ast']
    table_index = 0
    for line_number, raw in enumerate(source.read_text().splitlines(), 1):
        text = raw.strip()
        if not text:
            continue
        if text.startswith('Representation &'):
            continue
        if text.startswith('Records (classes) &'):
            for subset, cell in zip(['all','parsable','no_syntax','single','logic_focused'], text.rstrip('\\').replace('\\midrule','').split(' & ')[1:]):
                base = f'results/master_20261221/05_classification/controlled/debugbench/{subset}'
                add(cell, line_number, 'DebugBench subset='+subset, 'CLS02_DBG_'+subset.upper(),
                    [base+'/complete.json'], 'Record/class counts, not independent task counts',
                    'Generated from completed subset receipts', 'table population cell')
            continue
        if ' & ' in text and re.search(r'\d\.\d{3} \(', text):
            cells = text.rstrip('\\').split(' & ')
            for subset, cell in zip(['all','parsable','no_syntax','single','logic_focused'], cells[1:]):
                base = f'results/master_20261221/05_classification/controlled/debugbench/{subset}'
                add(cell, line_number, f'DebugBench native targets; subset={subset}; representation={table_methods[table_index]}',
                    'CLS02_DBG_'+subset.upper(), [base+'/per_seed.csv', base+'/complete.json'],
                    'Mean and sample SD over five overlapping grouped partitions, descriptive only',
                    'Numerical cells generated from checkpoint-verified predictions', 'table cell', 'LogisticRegression four-C grouped development policy; prior untuned')
            table_index += 1
            continue
        if text.startswith('\\') and not text.startswith('\\paragraph'):
            continue
        if text.startswith('\\paragraph'):
            text = re.sub(r'^\\paragraph\{[^}]*\}\s*', '', text)
        if text.startswith('On all') or text.startswith('These controls') or text.startswith('These analyses'):
            dataset, exp = 'DebugBench native injection categories', 'CLS02_DBG_ALL; related subset runs'
            evidence = ['results/master_20261221/05_classification/controlled/debugbench/all/per_seed.csv',
                        'results/master_20261221/17_manuscript/controlled_section.json']
            stats = 'Descriptive five-partition summaries; scoped paired component bootstrap, no global significance claim'
        elif text.startswith('An exhaustive audit'):
            dataset, exp = 'Both complete processed cohorts; decoder-v1', 'REP02_DECODER_V1_NUMERIC_AUDIT'
            evidence = ['results/master_20261221/04_representation_baselines/decoder_v1_cache_audit/complete.json',
                        'results/master_20261221/04_representation_baselines/decoder_v1_validity.json']
            stats = 'Exhaustive 256273-row numerical validation; invalid efficacy values excluded'
        elif text.startswith('A new 900'):
            dataset, exp = '900 selected Python sources; 800 jointly parsable', 'EXT03_PYTHON_SPANS'
            evidence = ['results/master_20261221/02_extractor_validation/python_spans_v1/complete.json',
                        'results/master_20261221/02_extractor_validation/python_spans_v1/per_coordinate.csv',
                        'results/master_20261221/02_extractor_validation/python_spans_v1/span_boundary_review.json']
            stats = 'Specified 17-coordinate count/span census; Wilson intervals approximate; sparse rare constructs'
        elif text.startswith('Across 256'):
            dataset, exp = '256273 processed records and task-stratified recall subset', 'DAT03_LSH;DAT03_RECALL_FOLLOWUP'
            evidence = ['results/master_20261221/03_data_integrity/near_duplicates/threshold_summary.csv',
                        'results/master_20261221/03_data_integrity/lsh_recall_followup_v1/recall.csv']
            stats = 'Exact verification of approximate candidates; closed-subset candidate recall, no corpus-wide absence guarantee'
        elif text.startswith('A separately specified'):
            dataset, exp = 'Synthetic finite-domain four-language transformations', 'ROB_SEMANTIC_WITNESSES'
            evidence = ['results/master_20261221/13_robustness/semantic_witnesses_v1/full.complete.json',
                        'results/master_20261221/13_robustness/semantic_witnesses_v1/full/summary.csv',
                        'results/master_20261221/13_robustness/semantic_witnesses_v1/release_consistency.json']
            stats = 'Constructed roster frequencies; 49 exhaustive contract inputs, correlated templates/language counterparts'
        elif text.startswith('The controlled corpus'):
            dataset, exp = 'Controlled source/contract counterfactuals and behavioral budgets', 'OBS_CONTRACT_V2;OBS_WITNESS_BUDGET'
            evidence = ['results/master_20261221/12_information_loss/source_contract_conflicts_v2/complete.json',
                        'results/master_20261221/12_information_loss/controlled_witness_budget_v1/summary.csv']
            stats = 'Constructed existence witnesses; five predetermined witness-choice seeds; exhaustive endpoint guaranteed by eligibility'
        else:
            raise RuntimeError(f'Unmapped prose at line {line_number}: {text[:70]}')
        for sentence in re.split(r'(?<=[.!?])\s+(?=[A-Z])', text):
            add(sentence, line_number, dataset, exp, evidence, stats,
                'Evidence-linked scoped internal review; independent manuscript adjudication pending')
    if table_index != 10:
        raise RuntimeError('Unexpected table coverage')
    save_csv(OUT / 'claims.csv', rows)
    save_json(metadata, dict(status='Completed', identity=identity, claims=len(rows),
              created_utc=datetime.now(timezone.utc).isoformat(),
              scope='Current generated section sentences and numeric table cells only; abstract/introduction and legacy atomic claim audit remain open'))
    central = ROOT / 'manuscript_claim_audit.csv'
    with central.open() as handle:
        existing = list(csv.DictReader(handle))
    old_ids = {row['claim_id'] for row in existing}
    for row in rows:
        if row['claim_id'] not in old_ids:
            existing.append(row)
    save_csv(central, existing)
    print(f'Linked {len(rows)} new sentence/cell claims; legacy audit not auto-verified', flush=True)


if __name__ == '__main__':
    main()
