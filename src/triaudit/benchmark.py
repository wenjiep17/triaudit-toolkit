"""Chronological benchmark runner and model-independent evaluation."""
from dataclasses import replace,asdict
from pathlib import Path
import csv,json,gzip,platform,time
import numpy as np
import sklearn,torch
from .data import temporal_split,write_jsonl
from .synthetic import generate
from .model import Config
from .estimator import TriAudit
from .baselines import Baseline
from .metrics import threshold,evaluate

BASELINES=('numeric','text','layout','num_text','num_layout','text_layout','all_logistic','all_forest')
ABLATIONS={'no_lds':{'use_lds':False},'no_align':{'align':0.},'no_orth':{'orth':0.},'no_cma':{'hierarchical':False},'no_quality':{'quality_gate':False,'modality_dropout':0.},'pooled_cross':{'pooled_cross':True}}


def write_csv(path,rows):
    with open(path,'w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def score_external(rows,validation_predictions,test_predictions,train_end=2015,valid_end=2017):
    """Evaluate any algorithm using ID-to-score dictionaries."""
    _,va,te=temporal_split(rows,train_end,valid_end)
    def unpack(part,pred):
        if set(pred)!={r['id'] for r in part}: raise ValueError('Prediction IDs must match partition exactly')
        scores=np.array([pred[r['id']] for r in part],dtype=float)
        if not np.isfinite(scores).all() or ((scores<0)|(scores>1)).any(): raise ValueError('Invalid scores')
        return [r['label'] for r in part],scores
    yv,sv=unpack(va,validation_predictions); yt,st=unpack(te,test_predictions)
    cut=threshold(yv,sv); return {'threshold':cut,**evaluate(yt,st,cut)}


def run(out,seeds=(0,1,2),n=800,epochs=8,quick=False):
    torch.set_num_threads(1); out=Path(out); out.mkdir(parents=True,exist_ok=True)
    studies=[('finance','standard',n,('full',*BASELINES,*ABLATIONS)),
             *((d,'standard',n,('full','numeric','all_logistic','all_forest')) for d in ('insurance','aml','valuation')),
             *(('finance',s,n,('full','all_logistic','no_quality') if s in ('missing','ocr_noise') else ('full','all_logistic')) for s in ('drift','missing','ocr_noise','limited_labels','label_noise')),
             ('finance','standard',n*2,('full','all_logistic'))]
    if quick: studies=[('finance','standard',n,('full','numeric','all_logistic','no_lds'))]
    results=[]; histories=[]; datasets=[]
    with gzip.open(out/'predictions.jsonl.gz','wt',encoding='utf-8') as predfile:
        for domain,scenario,size,methods in studies:
            for seed in seeds:
                rows=generate(domain,size,seed,scenario); tr,va,te=temporal_split(rows,2015,2017)
                key=f'{domain}/{scenario}/{size}/{seed}'; datasets.append(dict(dataset=key,domain=domain,scenario=scenario,size=size,seed=seed,train_ids=[r['id'] for r in tr],validation_ids=[r['id'] for r in va],test_ids=[r['id'] for r in te]))
                yv=[r['label'] for r in va]; yt=[r['label'] for r in te]
                for method in methods:
                    start=time.perf_counter()
                    if method in BASELINES: model=Baseline(method,seed).fit(tr); epoch=0
                    else:
                        cfg=replace(Config(seed=seed,epochs=epochs),**ABLATIONS.get(method,{})); model=TriAudit(cfg).fit(tr,va); epoch=model.best_epoch
                        histories.append(dict(dataset=key,method=method,config=asdict(cfg),history=model.history))
                    sv=model.predict_proba(va); st=model.predict_proba(te); cut=threshold(yv,sv)
                    results.append(dict(dataset=key,domain=domain,scenario=scenario,size=size,seed=seed,method=method,n_train=len(tr),n_valid=len(va),n_test=len(te),test_positive=sum(yt),best_epoch=epoch,threshold=cut,**evaluate(yt,st,cut),seconds=round(time.perf_counter()-start,4)))
                    for split,part,scores in [('validation',va,sv),('test',te,st)]:
                        for r,s in zip(part,scores): predfile.write(json.dumps(dict(dataset=key,method=method,split=split,id=r['id'],label=r['label'],score=float(s)))+'\n')
                print(key,flush=True)
    write_csv(out/'runs.csv',results)
    grouped={}
    for r in results: grouped.setdefault((r['domain'],r['scenario'],r['size'],r['method']),[]).append(r)
    board=[]
    for (domain,scenario,size,method),rs in grouped.items():
        row=dict(domain=domain,scenario=scenario,size=size,method=method,runs=len(rs))
        for metric in ('auc','ap','f1','precision','recall','mcc','brier'):
            vals=[r[metric] for r in rs]; row[metric+'_mean']=float(np.mean(vals)); row[metric+'_std']=float(np.std(vals))
        board.append(row)
    board.sort(key=lambda r:(r['domain'],r['scenario'],r['size'],-r['ap_mean']))
    write_csv(out/'leaderboard.csv',board); write_jsonl(out/'training_history.jsonl',histories); write_jsonl(out/'splits.jsonl',datasets)
    (out/'manifest.json').write_text(json.dumps(dict(source='synthetic',seeds=list(seeds),size=n,epochs=epochs,quick=quick,python=platform.python_version(),torch=str(torch.__version__),numpy=np.__version__,sklearn=sklearn.__version__,threads=1,runs=len(results),train_end=2015,valid_end=2017),indent=2))
    return results
