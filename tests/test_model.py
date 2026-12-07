from copy import deepcopy
import numpy as np
import pytest
import torch
from triaudit import TriAudit,Config
from triaudit.estimator import tensors
from triaudit.benchmark import score_external
from triaudit.metrics import evaluate


def test_predictions(fitted,partitions):
    te=partitions[2]; scores=fitted.predict_proba(te); assert scores.shape==(len(te),) and np.all((scores>=0)&(scores<=1))


def test_explain(fitted,partitions):
    r=partitions[2][0]; e=fitted.explain([r])[0]; assert len(e['chain'])==3
    assert all(r['text'][x['start']:x['end']]==x['text'] for x in e['chain'][1]['evidence'])
    assert all(x['page_index']<len(r['pages']) for x in e['chain'][2]['evidence'])


def test_missing(fitted,partitions):
    r=deepcopy(partitions[2][0]); r['pages']=[]; r['text']=''; e=fitted.explain([r])[0]
    assert e['chain'][1]['anomaly'] is None and e['chain'][2]['anomaly'] is None
    assert np.isfinite(e['risk_score'])


def test_checkpoint(fitted,partitions,tmp_path):
    fitted.save(tmp_path); other=TriAudit.load(tmp_path)
    assert np.array_equal(other.predict_proba(partitions[2]),fitted.predict_proba(partitions[2]))


def test_seed(fitted,partitions):
    again=TriAudit(Config(epochs=2)).fit(*partitions[:2]); assert np.array_equal(fitted.predict_proba(partitions[2]),again.predict_proba(partitions[2]))


def test_bad_split(partitions):
    with pytest.raises(ValueError): TriAudit().fit(partitions[1],partitions[0])


def test_external(fitted,partitions):
    tr,va,te=partitions; sv=fitted.predict_proba(va); st=fitted.predict_proba(te)
    v=dict(zip((r['id'] for r in va),sv)); t=dict(zip((r['id'] for r in te),st))
    result=score_external(tr+va+te,v,t); assert result['threshold']==fitted.cutoff and result['auc']==evaluate([r['label'] for r in te],st,fitted.cutoff)['auc']
    with pytest.raises(ValueError): score_external(tr+va+te,{},t)


def test_no_reference(fitted,partitions):
    old=fitted.net.seen.clone(); fitted.net.seen.zero_()
    try: assert all(c['anomaly'] is None for c in fitted.explain(partitions[2][:1])[0]['chain'])
    finally: fitted.net.seen.copy_(old)


def test_loss_one_class(fitted,partitions):
    rows=[r for r in partitions[0] if r['label']==0][:4]; x=tensors(fitted.features.transform(rows)[0]); out=fitted.net(*x); loss=fitted.net.loss(out,torch.zeros(4),torch.tensor(1.))
    assert torch.isfinite(loss)
