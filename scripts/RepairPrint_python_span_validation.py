"""Independent CPython AST count/span references on new real-source samples.

The reference uses no tree-sitter logic. Definitions are frozen before selected
program outcomes and disagreements are retained, not reconciled post hoc.
"""
import ast
from collections import Counter, defaultdict
from datetime import datetime, timezone
import csv
import fcntl
import hashlib
import json
from pathlib import Path
import sys

import pyarrow.parquet as pq
from repairprint.representation_v4 import extract, VERSION
from master_research_audit import digest, save_csv, save_json

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/master_20261221/02_extractor_validation/python_spans_v1'
TYPES = {
    'function': (ast.FunctionDef, ast.AsyncFunctionDef),
    'branch': (ast.If, ast.IfExp),
    'loop': (ast.For, ast.AsyncFor, ast.While),
    'break': (ast.Break,), 'continue': (ast.Continue,),
    'compound_assignment': (ast.AugAssign,), 'attribute': (ast.Attribute,),
    'call': (ast.Call,), 'return': (ast.Return,), 'yield': (ast.Yield, ast.YieldFrom),
    'exception_raise': (ast.Raise,), 'exception_handler': (ast.ExceptHandler,),
    'try': (ast.Try, ast.TryStar), 'with': (ast.With, ast.AsyncWith), 'assert': (ast.Assert,)
}
COORDINATES = list(TYPES) + ['literal_number', 'literal_null']


def reference(source):
    tree = ast.parse(source)
    data = source.encode()
    lines = data.splitlines(keepends=True)
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))
    spans = {key: [] for key in COORDINATES}
    for node in ast.walk(tree):
        keys = [key for key, types in TYPES.items() if isinstance(node, types)]
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float, complex)) and not isinstance(node.value, bool):
                keys.append('literal_number')
            if node.value is None:
                keys.append('literal_null')
        if not keys:
            continue
        start = offsets[node.lineno - 1] + node.col_offset
        end = offsets[node.end_lineno - 1] + node.end_col_offset
        for key in keys:
            # Python elif is an AST If but tree-sitter's separate elif_clause is
            # excluded by RepairPrint's existing branch definition.
            if key == 'branch' and isinstance(node, ast.If) and data[start:start + 4] == b'elif':
                continue
            spans[key].append((start, end))
    return spans


def wilson(successes, total):
    if total == 0:
        return [None, None]
    z = 1.959963984540054
    p = successes / total
    center = (p + z * z / (2 * total)) / (1 + z * z / total)
    half = z * ((p * (1 - p) / total + z * z / (4 * total * total)) ** .5) / (1 + z * z / total)
    return [max(0, center - half), min(1, center + half)]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lock = (OUT / 'run.lock').open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    definition = dict(source_sha256=digest(__file__), extractor=VERSION,
        reference='CPython ast.parse node UTF-8 byte coordinates; no tree-sitter oracle',
        coordinates=COORDINATES, candidate_limit=900,
        counting='One listed AST node; numeric excludes bool; elif excluded under existing branch grammar; comprehensions excluded from statement-loop count',
        spans='Entire listed AST node [start_byte,end_byte); no tokenizer/parser-definition adaptation after disagreements',
        selection='Fixed hash rank, new sample IDs and exact-source hashes, at most one source per existing split component',
        malformed='AST parse failures and RepairPrint parse failures reported separately; not silently scored as zero',
        analysis='Exploratory independent-parser validation; not independent human review or full 70-coordinate validity')
    protocol = OUT / 'definition.json'
    if protocol.exists():
        if json.loads(protocol.read_text())['definition'] != definition:
            raise RuntimeError('Changed span validation definition')
    else:
        save_json(protocol, dict(definition=definition, frozen_utc=datetime.now(timezone.utc).isoformat()))
    if (OUT / 'complete.json').exists():
        return
    excluded_ids, excluded_hashes = set(), set()
    paths = [ROOT / 'annotation/extractor_v2/sample_manifest.csv',
             ROOT / 'results/revision_v2/automated_extractor_audit/python_ast_comparison.csv']
    paths.extend(sorted((ROOT / 'results/revision_v3').glob('independent_python_ast*/*.csv')))
    exclusions = []
    for path in paths:
        if not path.exists():
            continue
        exclusions.append(dict(path=str(path.relative_to(ROOT)), sha256=digest(path)))
        with path.open() as handle:
            for row in csv.DictReader(handle):
                if row.get('sample_id'):
                    excluded_ids.add(row['sample_id'])
                if row.get('source_sha256'):
                    excluded_hashes.add(row['source_sha256'])
    population = []
    inputs = {}
    for cohort in ['public', 'codenet']:
        path = ROOT / f'data/processed/{cohort}/records.parquet'
        inputs[cohort] = digest(path)
        for batch in pq.ParquetFile(path).iter_batches(columns=['sample_id', 'language', 'buggy_code', 'split_group_id'], batch_size=2048):
            population.extend(r for r in batch.to_pylist() if r['language'] == 'python')
    selected, components, hashes = [], set(), set()
    for row in sorted(population, key=lambda r: hashlib.sha256(('python_spans_v1:' + r['sample_id']).encode()).digest()):
        checksum = hashlib.sha256(row['buggy_code'].encode()).hexdigest()
        if row['sample_id'] in excluded_ids or checksum in excluded_hashes or checksum in hashes or row['split_group_id'] in components:
            continue
        selected.append(row)
        components.add(row['split_group_id'])
        hashes.add(checksum)
        if len(selected) == 900:
            break
    selection = [dict(sample_id=r['sample_id'], split_group_id=r['split_group_id'], source_sha256=hashlib.sha256(r['buggy_code'].encode()).hexdigest()) for r in selected]
    save_json(OUT / 'selection.json', dict(inputs=inputs, exclusion_manifests=exclusions, selected=selection))
    comparisons, skipped, program_rows = [], [], []
    for row in selected:
        try:
            expected = reference(row['buggy_code'])
        except (SyntaxError, ValueError, RecursionError) as exc:
            skipped.append(dict(sample_id=row['sample_id'], reason='CPython parse failure', detail=type(exc).__name__))
            continue
        observed, _, _, _, spans = extract(row['buggy_code'], 'python', trace=True)
        if observed['parser_error']:
            skipped.append(dict(sample_id=row['sample_id'], reason='RepairPrint parse failure', detail='parser_error'))
            continue
        counts_equal, traces_equal = [], []
        for key in COORDINATES:
            truth = Counter(expected[key])
            extracted = Counter(tuple(span) for span in spans.get(key, []))
            common = sum((truth & extracted).values())
            count_equal = observed[key] == sum(truth.values())
            trace_equal = truth == extracted
            counts_equal.append(count_equal)
            traces_equal.append(trace_equal)
            comparisons.append(dict(sample_id=row['sample_id'], split_group_id=row['split_group_id'], coordinate=key,
                expected_count=sum(truth.values()), observed_count=observed[key], count_agreement=count_equal,
                span_true_positives=common, expected_spans=sum(truth.values()), predicted_spans=sum(extracted.values()),
                exact_span_agreement=trace_equal, expected_span_bytes=json.dumps(expected[key]),
                observed_span_bytes=json.dumps(list(extracted.elements()))))
        program_rows.append(dict(sample_id=row['sample_id'], exact_count_vector=all(counts_equal), exact_span_vector=all(traces_equal)))
    save_csv(OUT / 'comparisons.csv', comparisons)
    save_csv(OUT / 'parse_exclusions.csv', skipped, ['sample_id', 'reason', 'detail'])
    save_csv(OUT / 'programs.csv', program_rows)
    summaries = []
    for key in COORDINATES:
        rows = [r for r in comparisons if r['coordinate'] == key]
        successes = sum(r['count_agreement'] for r in rows)
        matched = sum(r['span_true_positives'] for r in rows)
        expected_n, predicted_n = sum(r['expected_spans'] for r in rows), sum(r['predicted_spans'] for r in rows)
        precision = matched / predicted_n if predicted_n else None
        recall = matched / expected_n if expected_n else None
        summaries.append(dict(coordinate=key, programs=len(rows), count_agreement=successes,
            count_disagreement_rate=1 - successes / len(rows) if rows else None,
            agreement_lower95=wilson(successes, len(rows))[0], agreement_upper95=wilson(successes, len(rows))[1],
            span_true_positives=matched, expected_spans=expected_n, predicted_spans=predicted_n,
            span_precision=precision, span_recall=recall,
            span_f1=2 * matched / (expected_n + predicted_n) if expected_n + predicted_n else None))
    save_csv(OUT / 'per_coordinate.csv', summaries)
    save_json(OUT / 'complete.json', dict(status='Completed', definition=definition,
        selected=len(selected), jointly_valid=len(program_rows), coordinates=len(COORDINATES), parse_exclusions=len(skipped),
        exact_count_vectors=sum(r['exact_count_vector'] for r in program_rows),
        exact_span_vectors=sum(r['exact_span_vector'] for r in program_rows),
        completed_utc=datetime.now(timezone.utc).isoformat(),
        limitations='One source per existing component reduces known dependence; Wilson intervals remain approximate. Seventeen coordinates only, no claim of complete extractor or human validation'))
    print(json.dumps(json.loads((OUT / 'complete.json').read_text())), flush=True)


if __name__ == '__main__':
    main()
