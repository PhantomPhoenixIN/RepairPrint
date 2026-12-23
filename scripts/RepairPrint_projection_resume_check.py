"""Run checkpoint-continuity checks in the actual CPU experiment environment."""
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
from RepairPrint_projection_matrix import train_checkpoint,task_identity,OUT,CACHE
from master_research_audit import save_json,digest


def main():
    CACHE.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(42);x=rng.normal(size=(80,7)).astype(np.float32);y=np.where(x[:,0]+x[:,1]>0,'a','b')
    checks=[]
    with TemporaryDirectory(prefix='resume_check_',dir=CACHE) as temp:
        folder=Path(temp)
        for learner,parameters,target in [('forest',dict(min_samples_leaf=1,max_features='sqrt'),60),
            ('hist_gb',dict(max_leaf_nodes=5,learning_rate=.1),40),('mlp',dict(hidden_layer_sizes=[8],alpha=.001),5)]:
            identity=dict(learner=learner,parameters=parameters,training_target=target)
            whole=train_checkpoint(x,y,['a','b'],learner,parameters,17,folder/f'{learner}_whole.joblib',identity)
            first=train_checkpoint(x,y,['a','b'],learner,parameters,17,folder/f'{learner}_resume.joblib',identity,stop_after=1)
            if first['complete']:raise RuntimeError('Interruption did not precede completion')
            resumed=train_checkpoint(x,y,['a','b'],learner,parameters,17,folder/f'{learner}_resume.joblib',identity)
            np.testing.assert_array_equal(whole['model'].predict_proba(x),resumed['model'].predict_proba(x))
            checks.append(dict(learner=learner,progress=resumed['progress'],exact_prediction_agreement=True))
    OUT.mkdir(parents=True,exist_ok=True)
    save_json(OUT/'resume_check.complete.json',dict(status='Completed',checks=checks,
        environment=task_identity({}),implementation_sha256=digest(__file__),scope='Serialized checkpoint continuity on synthetic data; not dataset efficacy'))
    print('CPU environment resume checks passed',flush=True)


if __name__=='__main__':main()
