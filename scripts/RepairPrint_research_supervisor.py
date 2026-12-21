"""Continue prepared jobs and publish validated evidence without releasing GPUs.

This is a scheduler for explicitly implemented studies, not a declaration that
the complete scientific agenda is implemented or complete.
"""
from datetime import datetime, timezone
import fcntl
import csv
import json
import logging
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from master_research_audit import digest, save_json, save_csv
from RepairPrint_handoff import step as handoff_step

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'artifacts/research_supervisor'
LOG = logging.getLogger('RepairPrint_research_supervisor')
STOP = False
SOURCE_SHA256 = digest(__file__)


def interrupted(signum, frame):
    global STOP
    STOP = True


def command(args, **kwargs):
    return subprocess.run(args, cwd=ROOT, capture_output=True, text=True, check=True, timeout=300, **kwargs)


def queue():
    payload = json.loads(command(['qstat', '-f', '-F', 'json']).stdout)
    return {key: value for key, value in payload.get('Jobs', {}).items()
            if value.get('Job_Owner', '').split('@')[0] == 'swaminathanj'}


def completed(path):
    return path.is_file() and json.loads(path.read_text()).get('status') == 'Completed'


def cpu_capacity(requested):
    jobs=queue()
    used=sum(int(job.get('Resource_List',{}).get('ncpus',0)) for job in jobs.values()
             if job.get('Job_Name','').startswith('RepairPrint') and job.get('queue')=='cpuq'
             and job.get('job_state') in ['R','Q','B','E'])
    return used+requested<=16


def prepare_gpu_tasks():
    python = ROOT / 'env-gpu/bin/python'
    ready = BASE / 'coderank_dependencies.ready.json'
    check = subprocess.run([str(python), '-c',
        'import json,einops,torch,transformers; print(json.dumps(dict(einops=einops.__version__,torch=torch.__version__,transformers=transformers.__version__)))'],
        cwd=ROOT, capture_output=True, text=True, timeout=60)
    if check.returncode == 0:
        packages = json.loads(check.stdout.strip().splitlines()[-1])
        if packages['einops'] != '0.8.1':
            raise RuntimeError('CodeRank dependency differs from declared version')
        if not ready.exists():
            save_json(ready, dict(status='Completed', packages=packages,
                                 verified_utc=datetime.now(timezone.utc).isoformat()))
    elif ready.exists():
        raise RuntimeError('Previously ready CodeRank dependency can no longer import')
    pending = ROOT / 'artifacts/gpu_pool/pending'
    pending.mkdir(parents=True, exist_ok=True)
    previous = None
    for number, stage, context in [(20, 'pilot', 512), (21, 'full', 512), (22, 'pilot', 8192), (23, 'full', 8192)]:
        marker = ROOT / f'cache/embeddings/master_20261221/coderank_{context}' / ('pilot.complete.json' if stage == 'pilot' else 'complete.json')
        deps = [str(ready), str(ROOT / 'results/master_20261221/04_representation_baselines/coderank_acquisition.complete.json')]
        if previous:
            deps.append(str(previous))
        spec = dict(argv=[str(python), str(ROOT / 'content/files/RepairPrint_coderank_embeddings.py'), '--stage', stage, '--context', str(context)],
                    cwd=str(ROOT), depends_on=deps, completion_marker=str(marker))
        descriptor = pending / f'{number:03d}_coderank_{stage}_{context}.json'
        if descriptor.exists() and json.loads(descriptor.read_text()) != spec:
            raise RuntimeError('Changed published GPU task descriptor')
        if not descriptor.exists():
            save_json(descriptor, spec)
        previous = marker


def continue_cpu(jobs):
    # Do not launch additional studies against the known-invalid v1 decoder cache.
    if not completed(ROOT / 'cache/embeddings/master_20261221/qwen_decoder_512_v2/complete.json'):
        return
    # Heavy controlled comparisons are limited to two current logical studies.
    active = [job for job in jobs.values() if job.get('job_state') in ['R', 'Q']
              and (job.get('Job_Name', '').startswith('RepairPrint_controlled')
                   or job.get('Job_Name', '').startswith('RepairPrint_group')
                   or job.get('Job_Name', '').startswith('RepairPrint_native')
                   or (job.get('Job_Name', '').startswith('RepairPrint_subset')
                       and job.get('Variable_List', {}).get('RP_PROBE_COHORT') == 'codenet'))]
    if len(active) >= 2:
        return
    if not cpu_capacity(2):
        return
    plans = [
        ('RepairPrint_native_failure', 'RepairPrint_subset_finite.pbs',
         'RP_PROBE_COHORT=codenet,RP_PROBE_SUBSET=failure_only',
         '05_classification/controlled_finite/codenet/failure_only/complete.json'),
        ('RepairPrint_native_binary', 'RepairPrint_subset_finite.pbs',
         'RP_PROBE_COHORT=codenet,RP_PROBE_SUBSET=accepted_binary',
         '05_classification/controlled_finite/codenet/accepted_binary/complete.json'),
        ('RepairPrint_group_codenet_080', 'RepairPrint_group_finite.pbs',
         'RP_PROBE_COHORT=codenet,RP_GROUP_THRESHOLD=0.80',
         '05_classification/controlled_sensitivity_finite/0.80/codenet/all/complete.json'),
        ('RepairPrint_group_codenet_095', 'RepairPrint_group_finite.pbs',
         'RP_PROBE_COHORT=codenet,RP_GROUP_THRESHOLD=0.95',
         '05_classification/controlled_sensitivity_finite/0.95/codenet/all/complete.json')]
    for name, script, variables, marker in plans:
        if completed(ROOT / 'results/master_20261221' / marker):
            continue
        # Scope also recognizes generic PBS successors by their inherited variables.
        required = dict(pair.split('=', 1) for pair in variables.split(','))
        def matches(job):
            environment = job.get('Variable_List', {})
            return job.get('Job_Name') == name or (isinstance(environment, dict) and all(environment.get(k) == v for k, v in required.items()))
        if any(matches(job) and job.get('job_state') in ['R', 'Q', 'H', 'B', 'E'] for job in jobs.values()):
            continue
        receipt = BASE / f'{name}.json'
        if receipt.exists():
            # Preserve failed/ambiguous submissions for diagnosis; never retry blindly.
            continue
        submitted = command(['qsub', '-N', name, '-v', variables,
                             '-o', str(ROOT / f'logs/master_20261221/{name}.out'),
                             '-e', str(ROOT / f'logs/master_20261221/{name}.err'),
                             str(ROOT / 'run_on_astra' / script)]).stdout.strip()
        save_json(receipt, dict(job_id=submitted, script=script, variables=variables,
                               submitted_utc=datetime.now(timezone.utc).isoformat(), completion_marker=marker))
        LOG.info('Submitted prepared CPU study name=%s job=%s', name, submitted)
        return  # Reconcile the actual queue before another submission.


def reconcile_registry():
    for name in ['experiment_registry.csv', 'experiment_completion_matrix.csv']:
        path = ROOT / name
        with path.open() as handle:
            rows = list(csv.DictReader(handle))
        changed = False
        for row in rows:
            if not row['experiment_id'].startswith(('CLS02_', 'CLS03_', 'APR03_', 'DAT03_', 'REP03_', 'REP02_DECODER_V2', 'RET03_')):
                continue
            evidence = ROOT / row['evidence']
            if evidence.is_file() and evidence.suffix == '.json' and completed(evidence):
                receipt = json.loads(evidence.read_text())
                if (row['experiment_id'].startswith('CLS02_') and
                        'qwen_decoder' in receipt.get('configuration', {}).get('methods', []) and
                        'controlled_finite' not in str(evidence) and 'sensitivity_finite' not in str(evidence)):
                    row.update(status='Failed', exit_status='0',
                        blocker='Execution complete; decoder-v1 scientific endpoint invalid (non-finite vectors). Other representation fits preserved; corrected decoder refit pending')
                    changed = True
                    continue
                if row['status'] != 'Completed':
                    row.update(status='Completed', exit_status='0')
                    changed = True
        if changed:
            save_csv(path, rows)


def recover_decoder_dependents(jobs):
    # Public refits can start as soon as their validated cohort is available.
    running_refit = any(j.get('Job_Name', '').startswith('RepairPrint_decoder_refit')
                        and j.get('job_state') in ['R', 'Q', 'H', 'B', 'E'] for j in jobs.values())
    plans = [('public', subset, 'original') for subset in ['all', 'parsable', 'no_syntax', 'single', 'logic_focused']]
    plans += [('public', 'all', threshold) for threshold in ['0.80', '0.90', '0.95']]
    plans += [('codenet', 'all', 'original'), ('codenet', 'all', '0.90')]
    if not running_refit and cpu_capacity(2):
        for cohort, subset, threshold in plans:
            if not completed(ROOT / f'cache/embeddings/master_20261221/qwen_decoder_512_v2/{cohort}/complete.json'):
                continue
            dataset = 'debugbench' if cohort == 'public' else 'codenet'
            folder = f'controlled_finite/{dataset}/{subset}' if threshold == 'original' else f'controlled_sensitivity_finite/{threshold}/{dataset}/{subset}'
            if completed(ROOT / f'results/master_20261221/05_classification/{folder}/complete.json'):
                continue
            submission = BASE / f'refit_{cohort}_{subset}_{threshold}.json'
            if submission.exists():
                continue
            job = command(['qsub', '-v', f'RP_REPAIR_COHORT={cohort},RP_REPAIR_SUBSET={subset},RP_REPAIR_THRESHOLD={threshold}',
                           '-o', str(ROOT / f'logs/master_20261221/refit_{cohort}_{subset}_{threshold}.out'),
                           '-e', str(ROOT / f'logs/master_20261221/refit_{cohort}_{subset}_{threshold}.err'),
                           str(ROOT / 'run_on_astra/RepairPrint_decoder_refit.pbs')]).stdout.strip()
            save_json(submission, dict(job_id=job, status='Submitted', completion_folder=folder))
            LOG.info('Submitted corrected decoder refit %s %s %s: %s', cohort, subset, threshold, job)
            break
    public_ready = ROOT / 'cache/embeddings/master_20261221/qwen_decoder_512_v2/public/complete.json'
    preparation = ROOT / 'results/master_20261221/07_retrieval/action_v4_v2/preparation.complete.json'
    if completed(public_ready):
        submit_once = [('retrieval_preparation_v2', preparation, 'RepairPrint_retrieval_prepare.pbs')]
        if completed(preparation):
            submit_once.append(('retrieval_pipeline_v2', ROOT / 'results/master_20261221/07_retrieval/action_v4_v2/full_scored.complete.json', 'RepairPrint_retrieval_pipeline.pbs'))
        for name, marker, script in submit_once:
            receipt = BASE / f'{name}.json'
            if receipt.exists() or completed(marker):
                continue
            if not cpu_capacity(4):
                continue
            job = command(['qsub', '-o', str(ROOT / f'logs/master_20261221/{name}.out'),
                           '-e', str(ROOT / f'logs/master_20261221/{name}.err'), str(ROOT / 'run_on_astra' / script)]).stdout.strip()
            save_json(receipt, dict(job_id=job, script=script, submitted_utc=datetime.now(timezone.utc).isoformat()))
        for number, stage in [(32, 'pilot'), (33, 'full')]:
            deps = [preparation] if stage == 'pilot' else [ROOT / 'results/master_20261221/07_retrieval/action_v4_v2/pilot_scored.complete.json']
            spec = dict(argv=['/home/swaminathanj/research_artifacts/NameSem/env/bin/python',
                             str(ROOT / 'content/files/RepairPrint_retrieval_generation.py'), '--stage', stage],
                        cwd=str(ROOT), depends_on=[str(p) for p in deps],
                        completion_marker=str(ROOT / f'results/master_20261221/07_retrieval/action_v4_v2/{stage}_generation.complete.json'))
            path = ROOT / f'artifacts/gpu_pool/pending/{number:03d}_retrieval_{stage}_v2.json'
            if not path.exists():
                save_json(path, spec)


def continue_coderank(jobs):
    if not cpu_capacity(2):
        return
    if any(job.get('Job_Name', '').startswith('RepairPrint_coderank_probes') and
           job.get('job_state') in ['R','Q','H','B','E'] for job in jobs.values()):
        return
    for context in [512,8192]:
        for cohort,dataset in [('public','debugbench'),('codenet','codenet')]:
            if not completed(ROOT/f'cache/embeddings/master_20261221/coderank_{context}/{cohort}/complete.json'):
                continue
            marker=ROOT/f'results/master_20261221/05_classification/controlled_coderank/{context}/{dataset}/all/complete.json'
            submission=BASE/f'coderank_probes_{context}_{cohort}.json'
            if completed(marker) or submission.exists():
                continue
            job=command(['qsub','-v',f'RP_REPAIR_COHORT={cohort},RP_EMBEDDING_CONTEXT={context}',
                '-o',str(ROOT/f'logs/master_20261221/coderank_probes_{context}_{cohort}.out'),
                '-e',str(ROOT/f'logs/master_20261221/coderank_probes_{context}_{cohort}.err'),
                str(ROOT/'run_on_astra/RepairPrint_coderank_probes.pbs')]).stdout.strip()
            save_json(submission,dict(job_id=job,completion_marker=str(marker),status='Submitted'))
            LOG.info('Submitted stronger embedding comparator context=%s cohort=%s job=%s',context,cohort,job)
            return


def publish_unlocked():
    if command(['git', 'branch', '--show-current']).stdout.strip() != 'research/journal-audit-20261221':
        raise RuntimeError('Unexpected Git branch; no automatic publication')
    live=ROOT/'results/master_20261221/01_audit/autonomous_execution'
    live.mkdir(parents=True,exist_ok=True)
    build_errors=[]
    try:
        command([str(ROOT/'.venv/bin/python'),str(ROOT/'scripts/RepairPrint_replay_controlled_predictions_v2.py')])
        command([str(ROOT/'.venv/bin/python'),str(ROOT/'scripts/RepairPrint_live_embedding_section.py')])
        inputs=sorted((ROOT/'paper').rglob('*.tex'))+sorted((ROOT/'paper/figures').glob('*.pdf'))
        fingerprint=__import__('hashlib').sha256(b''.join(path.read_bytes() for path in inputs)).hexdigest()
        marker=live/'manuscript_build.json'
        previous=json.loads(marker.read_text()) if marker.exists() else {}
        if previous.get('input_sha256')!=fingerprint:
            with (ROOT/'logs/master_20261221/autonomous_latex.log').open('w') as log:
                for _ in range(2):
                    subprocess.run(['pdflatex','-interaction=nonstopmode','-halt-on-error','main_master.tex'],
                        cwd=ROOT/'paper',stdout=log,stderr=subprocess.STDOUT,check=True,timeout=300)
            save_json(marker,dict(status='Completed',input_sha256=fingerprint,pdf_sha256=digest(ROOT/'paper/main_master.pdf'),
                scope='Draft compilation only; scientific submission acceptance gates remain open'))
    except Exception as exc:
        build_errors.append(repr(exc))
        LOG.exception('Metric/manuscript refresh failed; retaining earlier valid draft and continuing experiments')
    save_json(live/'publication_build_status.json',dict(status='Failed' if build_errors else 'Completed',errors=build_errors,
        updated_utc=datetime.now(timezone.utc).isoformat(),scope='Administrative refresh only, not whole-project completion'))
    result = command([str(ROOT / '.venv/bin/python'), str(ROOT / 'scripts/master_export_artifacts.py')])
    LOG.info('%s', result.stderr.strip()[-500:])
    reconcile_registry()
    # Only derived evidence is staged automatically; source edits stay under review.
    release_paths=['reproducibility/audit_20261221','experiment_registry.csv','experiment_completion_matrix.csv',
        'paper/main_master.pdf','paper/master_embedding_evidence.tex','research_execution/20261221/17_manuscript/live_embedding_claims']
    command(['git', 'add', '--', *release_paths])
    changed = subprocess.run(['git', 'diff', '--cached', '--quiet'], cwd=ROOT)
    if changed.returncode == 1:
        command(['git', 'commit', '--quiet', '--only', '-m', 'Record continuing derived research evidence', '--',
                 *release_paths])
        command(['git', 'push', 'origin', 'research/journal-audit-20261221'])
        LOG.info('Published derived evidence to authorized research branch')
    elif changed.returncode != 0:
        raise RuntimeError('Could not inspect staged evidence')


def publish():
    BASE.mkdir(parents=True, exist_ok=True)
    with (BASE / 'publication.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        publish_unlocked()


def execution_status():
    (ROOT/'results/master_20261221/01_audit/autonomous_execution').mkdir(parents=True,exist_ok=True)
    jobs=queue()
    selected={key:{'name':job.get('Job_Name'),'state':job.get('job_state'),'queue':job.get('queue'),
        'cpus':job.get('Resource_List',{}).get('ncpus'),'gpus':job.get('Resource_List',{}).get('ngpus'),
        'walltime_used':job.get('resources_used',{}).get('walltime')}
        for key,job in jobs.items() if job.get('Job_Name','').startswith('RepairPrint')}
    failed=[]
    for path in sorted((ROOT/'artifacts/gpu_pool/failed').glob('*.json')):
        failed.append(dict(task=path.stem,receipt=json.loads(path.read_text())))
    active=ROOT/'artifacts/gpu_pool/registry.json'
    dependencies=BASE/'coderank_dependencies.ready.json'
    save_json(ROOT/'results/master_20261221/01_audit/autonomous_execution/status.json',dict(
        status='Running',updated_utc=datetime.now(timezone.utc).isoformat(),jobs=selected,
        gpu=json.loads(active.read_text()) if active.exists() else None,failed_gpu_tasks=failed,
        handoff=json.loads((ROOT/'artifacts/gpu_pool/handoff_controller.json').read_text()) if (ROOT/'artifacts/gpu_pool/handoff_controller.json').exists() else None,
        manual_dependencies=[] if dependencies.exists() else ['CodeRank: install declared einops addition in Jupyter terminal'],
        scope='Prepared pipeline only. Unimplemented studies, independent human review and final scientific acceptance remain open; no automatic project-complete marker'))


def main():
    BASE.mkdir(parents=True, exist_ok=True)
    lock = (BASE / 'controller.lock').open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(name)s %(message)s',
                        handlers=[logging.StreamHandler(), logging.FileHandler(ROOT / 'logs/master_20261221/research_supervisor.log')])
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    started = time.monotonic()
    last_publication = started
    while not STOP and time.monotonic() - started < 94 * 3600:
        if (ROOT / 'artifacts/gpu_reservations.stop').exists() or completed(ROOT / 'artifacts/project.complete.json'):
            LOG.info('Explicit stop/whole-project completion; no new work submitted')
            return
        errors = []
        for label, action in [('dependencies', prepare_gpu_tasks), ('CPU scheduling', lambda: continue_cpu(queue())),
                              ('decoder recovery', lambda: recover_decoder_dependents(queue())),
                              ('CodeRank comparison',lambda: continue_coderank(queue())), ('registry', reconcile_registry),
                              ('two-hour GPU handoff',lambda: handoff_step(queue())),
                              ('execution status',execution_status)]:
            try:
                action()
            except Exception as exc:
                errors.append(dict(stage=label, error=repr(exc)))
                LOG.exception('Recoverable supervisor step failure: %s; GPU untouched', label)
        if time.monotonic() - last_publication >= 1800:
            try:
                publish()
            except Exception as exc:
                errors.append(dict(stage='publication', error=repr(exc)))
                LOG.exception('Publication failed; computations and GPU untouched')
            last_publication = time.monotonic()
        save_json(BASE / 'registry.json', dict(status='Running', pbs_job_id=os.getenv('PBS_JOBID'),
                  source_sha256=SOURCE_SHA256,
                  heartbeat_utc=datetime.now(timezone.utc).isoformat(), errors=errors,
                  scope='Prepared studies only; broader unimplemented acceptance gates remain open'))
        for _ in range(60):
            if STOP:
                break
            time.sleep(1)
    raise SystemExit(143)


if __name__ == '__main__':
    main()
