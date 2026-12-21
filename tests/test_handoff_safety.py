"""No live PBS mutation: verify acquire-before-release rejection gates."""
import json
import importlib.util
from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import RepairPrint_handoff as handoff


def evidence():
    old=dict(Job_Name='RepairPrint_worker',queue='gpuq',job_state='R',exec_vnode='gpu03:ngpus=1',Resource_List={'ngpus':1})
    new=dict(Job_Name='RepairPrint_handoff',queue='gpuq',job_state='R',exec_vnode='gpu02:ngpus=1',Resource_List={'ngpus':1})
    health=dict(job_id='new',cuda_test=True,status='Completed',challenge_nonce='fresh',device_uuid='GPU-new')
    park=dict(job_id='old',phase='parked',challenge_nonce='fresh',device_uuid='GPU-old')
    return old,new,health,park


def test_valid_fresh_allocated_replacement():
    assert handoff.retirement_gate('old','new',*evidence(),'fresh')


@pytest.mark.parametrize('kind',['queued','busy','stale_health','stale_park','cuda_failure','same_device','no_vnode','wrong_job'])
def test_unsafe_retirement_rejected(kind):
    old,new,health,park=evidence()
    if kind=='queued':new['job_state']='Q'
    if kind=='busy':park['phase']='busy'
    if kind=='stale_health':health['challenge_nonce']='stale'
    if kind=='stale_park':park['challenge_nonce']='stale'
    if kind=='cuda_failure':health['cuda_test']=False
    if kind=='same_device':health['device_uuid']='GPU-old'
    if kind=='no_vnode':new.pop('exec_vnode')
    if kind=='wrong_job':health['job_id']='another'
    assert not handoff.retirement_gate('old','new',old,new,health,park,'fresh')


def test_busy_worker_preserved(tmp_path,monkeypatch):
    monkeypatch.setattr(handoff,'BASE',tmp_path);monkeypatch.setattr(handoff,'STATE',tmp_path/'state.json')
    (tmp_path/'registry.json').write_text(json.dumps(dict(job_id='old',phase='busy')))
    old,*_=evidence();old['resources_used']={'walltime':'03:00:00'}
    monkeypatch.setattr(handoff.subprocess,'run',lambda *a,**k:pytest.fail('Busy GPU must not trigger handoff submission/cancellation'))
    handoff.step({'old':old})


def test_global_three_allocation_ceiling(tmp_path,monkeypatch):
    monkeypatch.setattr(handoff,'BASE',tmp_path);monkeypatch.setattr(handoff,'STATE',tmp_path/'state.json')
    (tmp_path/'registry.json').write_text(json.dumps(dict(job_id='old',phase='idle')))
    old,*_=evidence();old['resources_used']={'walltime':'03:00:00'}
    foreign=dict(Job_Name='TrajCode',queue='gpuq',job_state='R')
    monkeypatch.setattr(handoff.subprocess,'run',lambda *a,**k:pytest.fail('Never allocate a fourth GPU'))
    handoff.step({'old':old,'foreign1':foreign,'foreign2':foreign})
    assert json.loads((tmp_path/'state.json').read_text())['pending'] is None


def test_unrelated_job_never_deleted(monkeypatch):
    monkeypatch.setattr(handoff.subprocess,'run',lambda *a,**k:pytest.fail('Unrelated qdel attempted'))
    with pytest.raises(RuntimeError):handoff.delete_owned('foreign',{'foreign':dict(Job_Name='TrajCode',queue='gpuq')})


def worker_module():
    path=Path(__file__).resolve().parents[1]/'content/files/RepairPrint_gpu_worker.py'
    sys.path.insert(0,str(path.parent))
    spec=importlib.util.spec_from_file_location('RepairPrint_worker_safety',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize('payload',['{','[]'])
def test_invalid_registry_does_not_abort_worker(tmp_path,monkeypatch,payload):
    worker=worker_module();monkeypatch.setattr(worker,'BASE',tmp_path)
    (tmp_path/'registry.json').write_text(payload)
    worker.registry_update(dict(phase='idle'))
    assert json.loads((tmp_path/'registry.json').read_text())['phase']=='idle'


@pytest.mark.parametrize('payload',['{','[]'])
def test_invalid_challenge_does_not_abort_worker(tmp_path,monkeypatch,payload):
    worker=worker_module();monkeypatch.setattr(worker,'BASE',tmp_path)
    (tmp_path/'handoff_challenge.json').write_text(payload)
    class NoCUDA:
        @staticmethod
        def ones(*args,**kwargs):pytest.fail('Invalid challenge should not invoke CUDA')
    monkeypatch.setitem(sys.modules,'torch',NoCUDA)
    worker.health_tick('old','successor','GPU-old')
