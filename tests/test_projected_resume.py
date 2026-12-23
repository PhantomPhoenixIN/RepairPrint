"""Optimizer/tree/RNG continuity across actual serialized checkpoint reloads."""
from pathlib import Path
import sys
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from RepairPrint_projection_matrix import train_checkpoint


@pytest.mark.parametrize('learner,parameters,target',[
    ('forest',dict(min_samples_leaf=1,max_features='sqrt'),60),
    ('hist_gb',dict(max_leaf_nodes=5,learning_rate=.1),40),
    ('mlp',dict(hidden_layer_sizes=[8],alpha=.001),5)])
def test_checkpoint_resume_matches_uninterrupted(tmp_path,learner,parameters,target):
    rng=np.random.default_rng(42);x=rng.normal(size=(80,7)).astype(np.float32)
    y=np.where(x[:,0]+x[:,1]>0,'a','b');labels=['a','b']
    identity=dict(learner=learner,parameters=parameters,training_target=target)
    whole=train_checkpoint(x,y,labels,learner,parameters,17,tmp_path/'whole.joblib',identity)
    first=train_checkpoint(x,y,labels,learner,parameters,17,tmp_path/'resume.joblib',identity,stop_after=1)
    assert not first['complete']
    resumed=train_checkpoint(x,y,labels,learner,parameters,17,tmp_path/'resume.joblib',identity)
    assert resumed['complete'] and resumed['progress']==target
    np.testing.assert_array_equal(whole['model'].predict_proba(x),resumed['model'].predict_proba(x))
    if learner=='mlp':
        for a,b in zip(whole['model'].coefs_,resumed['model'].coefs_):np.testing.assert_array_equal(a,b)
