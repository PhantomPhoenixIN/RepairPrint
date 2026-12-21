"""Executable finite-domain invariance/sensitivity study, all four languages."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import argparse
import fcntl
import hashlib
import itertools
import json
import os
from pathlib import Path
import re
import resource
import subprocess
from tempfile import TemporaryDirectory
import time
import uuid

import numpy as np
from repairprint.representation import FAMILIES
from repairprint.representation_v4 import extract, VERSION
from repairprint.sandbox import PYTHON, JAVA_ENV, JAVA, JAVAC
from repairprint.sandbox_runtime_v2 import isolated, preflight, fingerprint
from master_research_audit import digest, save_csv, save_json

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/master_20261221/13_robustness/semantic_witnesses_v1'
DOMAIN = list(itertools.product(range(-3, 4), repeat=2))
FAMILIES_TESTED = ['literal', 'operator', 'operand_exchange', 'argument_exchange', 'variable',
                   'initialization', 'boundary', 'return_value', 'type', 'data_flow', 'control_flow', 'argument_selection']


def fixture(language, family, k, defective=False, equivalent=False):
    py = language == 'python'
    absolute = 'Math.abs' if language == 'java' else 'abs'
    helper = ''
    if family == 'literal':
        body = f'return x + {k + int(defective)}'
    elif family == 'operator':
        body = f"return x {'-' if defective else '+'} {k}*y"
    elif family == 'operand_exchange':
        body = f'return y - {k}*x' if defective else f'return x - {k}*y'
    elif family == 'argument_exchange':
        helper = f'def g(x, y):\n    return x - {k}*y\n' if py else f'int g(int x, int y) {{ return x - {k}*y; }}\n'
        body = 'return g(y, x)' if defective else 'return g(x, y)'
    elif family == 'variable':
        body = f'z = x + {k}\nreturn z + {"x" if defective else "y"}' if py else f'int z = x + {k}; return z + {"x" if defective else "y"};'
    elif family == 'initialization':
        if py:
            loop = f'i = 0\nwhile i < abs(x):\n    z += i*{k}\n    i += 1' if equivalent else f'for i in range(abs(x)):\n    z += i*{k}'
            body = f'z = {k if defective else 0}\n{loop}\nreturn z + y'
        else:
            loop = f'int i=0; while(i<{absolute}(x)) {{ z += i*{k}; i++; }}' if equivalent else f'for(int i=0;i<{absolute}(x);i++) {{ z += i*{k}; }}'
            body = f'int z={k if defective else 0}; {loop} return z+y;'
    elif family == 'boundary':
        condition = f'x {"<=" if defective else "<"} y'
        if equivalent:
            condition = 'not (x >= y)' if py else '!(x >= y)'
        body = f'if {condition}:\n    return {k}\nreturn 0' if py else f'if({condition}) {{ return {k}; }} return 0;'
    elif family == 'return_value':
        body = f'if x < 0:\n    return -{k}\nreturn {k + int(defective)}' if py else f'if(x<0) {{ return -{k}; }} return {k + int(defective)};'
    elif family == 'type':
        if py:
            initialization = 'int((x+y)/2.0)' if defective else 'float(x+y)/2.0'
            body = f'z = {initialization}\nreturn int(2*z)+{k}'
        else:
            initialization = 'int z=(int)((x+y)/2.0f);' if defective else 'float z=(x+y)/2.0f;'
            body = initialization + f' return (int)(2*z)+{k};'
    elif family == 'data_flow':
        body = f'a=x+y+{k}\nb=x-y\nreturn a*{"a" if defective else "b"}' if py else f'int a=x+y+{k}; int b=x-y; return a*{"a" if defective else "b"};'
    elif family == 'control_flow':
        condition = 'y>0' if defective else 'x>0'
        body = f'if {condition}:\n    return x+{k}\nreturn -y' if py else f'if({condition}) {{ return x+{k}; }} return -y;'
    elif family == 'argument_selection':
        body = f'return {absolute}({"y" if defective else "x"})+{k}*y'
    else:
        raise ValueError(family)
    if py:
        return helper + 'def f(x, y):\n' + '\n'.join('    ' + line for line in body.splitlines()) + '\n'
    if not body.rstrip().endswith(';'):
        body += ';'
    source = helper + 'int f(int x, int y) { ' + body + ' }\n'
    if language == 'java':
        source = source.replace('int g(', 'static int g(').replace('int f(', 'static int f(')
    return source


def expected(family, k, x, y):
    if family == 'literal': return x + k
    if family == 'operator': return x + k*y
    if family in ['operand_exchange', 'argument_exchange']: return x - k*y
    if family == 'variable': return x + k + y
    if family == 'initialization': return k*abs(x)*(abs(x)-1)//2 + y
    if family == 'boundary': return k if x < y else 0
    if family == 'return_value': return -k if x < 0 else k
    if family == 'type': return x + y + k
    if family == 'data_flow': return (x+y+k)*(x-y)
    if family == 'control_flow': return x+k if x > 0 else -y
    if family == 'argument_selection': return abs(x)+k*y
    raise ValueError(family)


def variants(source, language, family, k):
    yield 'canonical', 'canonical', source
    mapping = dict(x='first', y='second', z='acc', i='idx', a='left', b='right')
    renamed = re.sub(r'\b(x|y|z|i|a|b)\b', lambda m: mapping[m.group()], source)
    yield 'identifier_rename', 'preserving', renamed
    comment = '# if x <= y: return 999\n' if language == 'python' else '/* if (x <= y) { return 999; } */\n'
    yield 'comment', 'preserving', comment + source
    formatted = re.sub(r'(?m)^( +)', lambda m: m.group()*2, source) if language == 'python' else source.replace(';', ';\n').replace('{', '{\n').replace('}', '\n}\n')
    yield 'formatting', 'preserving', formatted
    parenthesized = re.sub(r'(?m)\breturn (.+)$', lambda m: 'return (' + m.group(1) + ')', source) if language == 'python' else re.sub(r'\breturn ([^;]+);', lambda m: 'return (' + m.group(1) + ');', source)
    yield 'parenthesization', 'preserving', parenthesized
    unused = source.replace('def f(x, y):\n', 'def f(x, y):\n    repairprint_unused = 0\n') if language == 'python' else source.replace('int f(int x, int y) {', 'int f(int x, int y) { int repairprint_unused = 0;')
    yield 'unused_local', 'preserving', unused
    if family in ['initialization', 'boundary']:
        yield 'equivalent_loop' if family == 'initialization' else 'equivalent_condition', 'preserving', fixture(language, family, k, equivalent=True)
    yield family, 'defect_inducing', fixture(language, family, k, defective=True)


def execute(language, source):
    nonce = 'REPAIRPRINT_WITNESS_' + uuid.uuid4().hex
    if language == 'python':
        driver = '\n'.join(f'print(f({x}, {y}))' for x, y in DOMAIN) + f'\nprint({nonce!r})\n'
        program = source + '\n' + driver
        filename, compiler, runner, memory = 'subject.py', None, [PYTHON, '-I', 'subject.py'], 512*1024**2
    elif language == 'java':
        driver = '\n'.join(f'System.out.println(f({x}, {y}));' for x, y in DOMAIN)
        program = 'public class Main {\n' + source + '\npublic static void main(String[] args) {\n' + driver + f'\nSystem.out.println("{nonce}");\n}}\n}}\n'
        filename, compiler = 'Main.java', [*JAVA_ENV, JAVAC, '-J-Xmx256m', '-J-XX:ActiveProcessorCount=1', 'Main.java']
        runner, memory = [*JAVA_ENV, JAVA, '-Xmx256m', '-XX:ActiveProcessorCount=1', '-cp', '.', 'Main'], 4*1024**3
    else:
        driver = '\n'.join(f'printf("%d\\n", f({x}, {y}));' for x, y in DOMAIN)
        program = '#include <stdio.h>\n#include <stdlib.h>\n' + source + '\nint main(void) {\n' + driver + f'\nputs("{nonce}"); return 0;\n}}\n'
        filename = 'subject.c' if language == 'c' else 'subject.cpp'
        compiler = ['/usr/bin/gcc' if language == 'c' else '/usr/bin/g++', '-std=c11' if language == 'c' else '-std=c++17', '-O0', filename, '-o', 'subject']
        runner, memory = ['/work/subject'], 1024**3
    with TemporaryDirectory(prefix='RepairPrint_witness_') as temp:
        work = Path(temp)
        (work / filename).write_text(program)
        if compiler:
            code, evidence = isolated(work, compiler, 25, memory)
            if code != 0:
                return dict(status='compile_failure', diagnostic=evidence[:2000])
        code, evidence = isolated(work, runner, 5, memory)
        lines = evidence.splitlines()
        if code != 0 or not lines or lines[-1] != nonce:
            return dict(status='execution_failure', diagnostic=evidence[:2000])
        try:
            values = [int(line) for line in lines[:-1]]
        except ValueError:
            return dict(status='invalid_output', diagnostic=evidence[:2000])
        if len(values) != len(DOMAIN):
            return dict(status='incomplete_domain', diagnostic=evidence[:2000])
        return dict(status='Completed', outputs=values)


def evaluate(item):
    language, family, k, configuration, cache = item
    path = Path(cache) / f'{language}_{family}_{k}.json'
    if path.exists():
        saved = json.loads(path.read_text())
        if saved['configuration'] != configuration:
            raise RuntimeError('Changed witnessed-case configuration')
        return saved
    started = time.monotonic()
    before_self, before_children = resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN)
    source = fixture(language, family, k)
    def representation_source(fragment):
        return 'class RepairPrintSubject {\n' + fragment + '\n}\n' if language == 'java' else fragment
    baseline = extract(representation_source(source), language)[0]
    target = [expected(family, k, x, y) for x, y in DOMAIN]
    rows = []
    for transformation, kind, changed in variants(source, language, family, k):
        extracted_source = representation_source(changed)
        observed = extract(extracted_source, language)[0]
        run = execute(language, changed)
        outcomes = run.get('outputs', [])
        differences = [i for i, (a, b) in enumerate(zip(target, outcomes)) if a != b]
        verified = (run['status'] == 'Completed' and observed['parser_error'] == 0 and
                    (bool(differences) if kind == 'defect_inducing' else not differences))
        coordinates = [name for name in FAMILIES if baseline[name] is not None and observed[name] is not None]
        delta = np.asarray([observed[name] - baseline[name] for name in coordinates], dtype=float)
        rows.append(dict(language=language, family=family, template=k, transformation=transformation, kind=kind,
            verified=verified, execution_status=run['status'], parser_error=observed['parser_error'],
            source_sha256=hashlib.sha256(extracted_source.encode()).hexdigest(), fixture_fragment_sha256=hashlib.sha256(changed.encode()).hexdigest(), supported_coordinates=len(coordinates),
            vector_equal=baseline == observed, changed_coordinates=int(np.count_nonzero(delta)), l1_distance=float(np.abs(delta).sum()),
            l2_distance=float(np.linalg.norm(delta)), differing_inputs=len(differences),
            first_witness=None if not differences else dict(x=DOMAIN[differences[0]][0], y=DOMAIN[differences[0]][1], expected=target[differences[0]], observed=outcomes[differences[0]]),
            outputs=outcomes, diagnostic=run.get('diagnostic'), values=observed))
    after_self, after_children = resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu_seconds = (after_self.ru_utime + after_self.ru_stime + after_children.ru_utime + after_children.ru_stime -
                   before_self.ru_utime - before_self.ru_stime - before_children.ru_utime - before_children.ru_stime)
    saved = dict(configuration=configuration, language=language, family=family, template=k, rows=rows,
                 case_wall_seconds=time.monotonic()-started, worker_and_waited_children_cpu_seconds=cpu_seconds)
    save_json(path, saved)
    return saved


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--stage', choices=['pilot', 'full'], required=True)
    args = cli.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    lock = (OUT / 'run.lock').open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    protocol = OUT / 'definition.json'
    configuration = dict(implementation_sha256=digest(__file__), extractor=VERSION, runtime=fingerprint(),
        domain=DOMAIN, families=FAMILIES_TESTED, templates=[1, 2, 3], languages=['python', 'java', 'c', 'cpp'],
        status='Exploratory controlled synthetic study; no independent human annotation',
        endpoints='Exact 70-coordinate invariance under witnessed finite-domain preservation; sensitivity under witnessed behavioral change; raw L1/L2 distances',
        gate='All canonical/preserving variants match all 49 contract inputs; each defect compiles/runs and differs on >=1 input; parser-valid source required',
        scope='Finite declared input contract only; repetitions across templates are not independent real-world defects')
    # JSON canonicalization converts tuple domain entries to lists before resume comparison.
    configuration = json.loads(json.dumps(configuration))
    if protocol.exists() and json.loads(protocol.read_text())['configuration'] != configuration:
        raise RuntimeError('Changed protocol/runtime; preserve old results and version the study')
    if not protocol.exists():
        save_json(protocol, dict(configuration=configuration, frozen_utc=datetime.now(timezone.utc).isoformat()))
    if args.stage == 'full' and not (OUT / 'pilot.complete.json').exists():
        raise RuntimeError('Successful semantic pilot required')
    cache = ROOT / 'cache/master_20261221/semantic_witnesses_v1'
    cache.mkdir(parents=True, exist_ok=True)
    preflight()
    started = time.monotonic()
    templates = [1] if args.stage == 'pilot' else [1, 2, 3]
    items = [(language, family, k, configuration, str(cache)) for language in configuration['languages'] for family in FAMILIES_TESTED for k in templates]
    rows = []
    with ProcessPoolExecutor(max_workers=4) as pool:
        for n, result in enumerate(pool.map(evaluate, items, chunksize=1), 1):
            rows.extend(result['rows'])
            print(f'Validated {args.stage} case {n}/{len(items)}', flush=True)
    bad = [row for row in rows if not row['verified']]
    stage = OUT / args.stage
    stage.mkdir(exist_ok=True)
    save_json(stage / 'per_transformation.json', rows)
    compact = [{k: json.dumps(v) if isinstance(v, (dict, list)) else v for k, v in row.items() if k not in ['values', 'outputs']} for row in rows]
    save_csv(stage / 'per_transformation.csv', compact)
    summaries = []
    for language, transformation, kind in sorted({(r['language'], r['transformation'], r['kind']) for r in rows}):
        group = [r for r in rows if r['language'] == language and r['transformation'] == transformation and r['kind'] == kind]
        valid = [r for r in group if r['verified']]
        summaries.append(dict(language=language, transformation=transformation, kind=kind, variants=len(group), verified=len(valid),
                              unchanged=sum(r['vector_equal'] for r in valid), changed=sum(not r['vector_equal'] for r in valid),
                              invariance_rate=sum(r['vector_equal'] for r in valid)/len(valid) if valid else None,
                              sensitivity_rate=sum(not r['vector_equal'] for r in valid)/len(valid) if valid else None))
    save_csv(stage / 'summary.csv', summaries)
    usage = resource.getrusage(resource.RUSAGE_SELF)
    save_json(OUT / f'{args.stage}.attempt.json', dict(status='Failed' if bad else 'Completed', cases=len(items), variants=len(rows),
              failed_validation=len(bad), configuration=configuration, wall_seconds=time.monotonic()-started,
              parent_cpu_seconds=usage.ru_utime+usage.ru_stime, parent_peak_rss_kib=usage.ru_maxrss,
              child_accounting='Compiler/runner/worker totals not fully measured; parent CPU time is not total CPU-hours',
              gpu_hours=0, generated_tokens=0, pbs_job_id=os.getenv('PBS_JOBID')))
    if bad:
        raise RuntimeError(f'{len(bad)} failed witness assumptions; preserve and diagnose, do not label them valid transformations')
    save_json(OUT / f'{args.stage}.complete.json', dict(status='Completed', cases=len(items), variants=len(rows),
              attempt_sha256=digest(OUT / f'{args.stage}.attempt.json'),
              scope='Controlled finite-domain synthetic witnesses; not real-defect prevalence or universal semantic equivalence'))


if __name__ == '__main__':
    main()
