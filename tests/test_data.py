from copy import deepcopy
import numpy as np
import pytest
from triaudit.data import Features,validate,temporal_split,chunks,read_jsonl,write_jsonl
from triaudit.synthetic import generate
from triaudit.domains import edgar_join,beneish,DOMAINS

@pytest.mark.parametrize('domain',list(DOMAINS))
def test_generators(domain):
    a=generate(domain,800,0); assert a==generate(domain,800,0)
    tr,va,te=temporal_split(a,2015,2017)
    assert max(r['year'] for r in tr)<min(r['year'] for r in va)<min(r['year'] for r in te)
    assert len({r['id'] for r in a})==800


def test_train_only(partitions):
    tr,va,te=partitions; f=Features().fit(tr); before=f.state(); f.transform(va+te)
    assert f.state()==before
    assert np.isclose(f.mean[0],np.mean([r['numeric'][f.names[0]] for r in tr]))


def test_lds(partitions):
    f=Features().fit(partitions[0]); p={'kind':'page-0','boxes':{'table':[.1,.2,.4,.3]}}
    g,lds,d=f.layout(p,'new'); assert 0<=lds<=2 and np.isclose(lds,d['table']) and len(g)==14
    p['boxes']['table']=f.templates['["*", "page-0", "table"]']; assert f.layout(p,'new')[1]<1e-12


def test_invalid(partitions):
    r=deepcopy(partitions[0][0]); r['pages'][0]['boxes']['header']=[0,.8,.3,.4]
    with pytest.raises(ValueError): validate([r])
    with pytest.raises(ValueError): validate([partitions[0][0]]*2)


def test_chunks():
    s='word '*110; spans=chunks(s); assert spans[0][0]==0 and spans[-1][1]==len(s.rstrip())


def test_roundtrip(tmp_path,partitions):
    p=tmp_path/'data.jsonl'; write_jsonl(p,partitions[0][:3]); assert read_jsonl(p)==partitions[0][:3]


def test_join():
    f=[{'cik':'000123','fiscal_year':2015}]; e=[{'cik':123,'fiscal_year':2015,'release_year':2018}]
    assert edgar_join(f,e,2017)[0]['label']==0 and edgar_join(f,e,2018)[0]['label']==1


def test_beneish():
    ratios=dict.fromkeys(['DSRI','GMI','AQI','SGI','DEPI','SGAI','LVGI','TATA'],1.)
    assert np.isclose(beneish(ratios),2.199)
