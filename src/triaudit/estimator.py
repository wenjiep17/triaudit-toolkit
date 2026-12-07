"""Training, validation selection, inference and portable checkpoints."""
from dataclasses import asdict
import json
from pathlib import Path
import random
import numpy as np
import torch
from torch.nn import functional as F
from .data import Features, validate
from .model import Config, TriAuditNet
from .metrics import threshold, evaluate


def tensors(arrays):
    return tuple(torch.from_numpy(a) for a in arrays)


class TriAudit:
    def __init__(self, config=None):
        self.config=config or Config()

    def fit(self, train, valid):
        validate(train,True); validate(valid,True)
        if not train or not valid or max(r['year'] for r in train)>=min(r['year'] for r in valid) or {r['id'] for r in train}&{r['id'] for r in valid}:
            raise ValueError('Training and validation must be disjoint and chronological')
        if any({r['label'] for r in part}!={0,1} for part in (train,valid)):
            raise ValueError('Both classes required in each partition')
        cfg=self.config
        torch.manual_seed(cfg.seed); random.seed(cfg.seed); rng=np.random.default_rng(cfg.seed)
        self.features=Features(use_lds=cfg.use_lds).fit(train)
        x=tensors(self.features.transform(train)[0]); vx=tensors(self.features.transform(valid)[0]); y=torch.tensor([r['label'] for r in train],dtype=torch.float32); vy=np.array([r['label'] for r in valid])
        self.net=TriAuditNet(x[0].shape[1],x[1].shape[2],cfg)
        opt=torch.optim.AdamW(self.net.parameters(),lr=cfg.lr,weight_decay=1e-4)
        pos_weight=(len(y)-y.sum())/y.sum(); best=-1.; self.history=[]
        for epoch in range(cfg.epochs):
            self.net.train(); losses=[]
            for idx in np.array_split(rng.permutation(len(y)),int(np.ceil(len(y)/cfg.batch_size))):
                out=self.net(*(a[idx] for a in x)); loss=self.net.loss(out,y[idx],pos_weight)
                opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(self.net.parameters(),5.); opt.step()
                self.net.update_centers(out[1].detach(),y[idx],out[-1]); losses.append(float(loss.detach()))
            scores=self._scores(vx); cut=threshold(vy,scores); metrics=evaluate(vy,scores,cut)
            self.history.append({'epoch':epoch+1,'loss':float(np.mean(losses)),**metrics})
            if metrics['ap']>best:
                best=metrics['ap']; state={k:v.detach().clone() for k,v in self.net.state_dict().items()}; self.best_epoch=epoch+1
        self.net.load_state_dict(state); self.net.eval()
        # Refit reference centroids at the selected weights, on training data only.
        with torch.no_grad():
            self.net.seen.zero_(); self.net.centers.zero_(); sums=torch.zeros_like(self.net.centers); counts=torch.zeros(3)
            for i in range(0,len(y),256):
                o=self.net(*(a[i:i+256] for a in x)); m=(y[i:i+256,None]==0)&o[-1]
                sums+=(o[1]*m.unsqueeze(-1)).sum(0); counts+=m.sum(0)
            self.net.centers.copy_(sums/counts[:,None].clamp_min(1)); self.net.seen.copy_(counts>0)
        self.cutoff=threshold(vy,self._scores(vx)); return self

    @torch.no_grad()
    def _scores(self,x):
        self.net.eval()
        return torch.cat([self.net(*(a[i:i+256] for a in x))[0].sigmoid() for i in range(0,len(x[0]),256)]).numpy()

    def predict_proba(self,rows):
        return self._scores(tensors(self.features.transform(rows)[0]))

    @torch.no_grad()
    def explain(self,rows,top=3):
        if top<1: raise ValueError('top must be positive')
        arrays,meta=self.features.transform(rows); x=tensors(arrays); self.net.eval()
        output=[]
        for i,r in enumerate(rows):
            inp=tuple(a[i:i+1] for a in x); logits,h,att,gate,sa,available=self.net(*inp); score=float(logits.sigmoid()[0]); q=inp[-1][0]
            anomaly=1-F.cosine_similarity(h[0],self.net.centers,dim=1)
            anomalies=[float(anomaly[m].clamp(0,2)) if available[0,m] and self.net.seen[m] and self.net.centers[m].norm()>1e-8 else None for m in range(3)]
            n=[]; count=len(self.features.names)
            for j,name in enumerate(self.features.names):
                if inp[0][0,count+j]==0: continue
                changed=inp[0].clone(); changed[0,j]=0.
                delta=score-float(self.net(changed,*inp[1:])[0].sigmoid()[0])
                n.append({'feature':name,'value':float(r['numeric'][name]),'score_delta':delta})
            n.sort(key=lambda p:abs(p['score_delta']),reverse=True)
            t=[{'start':a,'end':b,'text':r['text'][a:b],'attention':float(att[0,j])} for j,(a,b) in enumerate(meta[i]['spans'])]
            t.sort(key=lambda p:p['attention'],reverse=True)
            v=[{'page_index':j,'lds':lds if self.config.use_lds and dist else None,'anchor_distances':dist if self.config.use_lds else {},'quality':quality} for j,lds,dist,quality in meta[i]['pages']]
            output.append({'id':r['id'],'risk_score':score,'flag':score>=self.cutoff,'threshold':self.cutoff,'quality':q.tolist(),'gate_mean':float(gate.mean()) if self.config.hierarchical else None,'modality_attention':sa[0].tolist() if self.config.hierarchical else None,'chain':[{'modality':m,'anomaly':a,'evidence':e[:top]} for m,a,e in zip(('numeric','text','layout'),anomalies,(n,t,v))]})
        return output

    def save(self,path):
        p=Path(path); p.mkdir(parents=True,exist_ok=True)
        (p/'model.json').write_text(json.dumps({'config':asdict(self.config),'features':self.features.state(),'threshold':self.cutoff,'best_epoch':self.best_epoch,'format':1},indent=2),encoding='utf-8')
        torch.save(self.net.state_dict(),p/'weights.pt')

    @classmethod
    def load(cls,path):
        p=Path(path); state=json.loads((p/'model.json').read_text(encoding='utf-8'))
        if state['format']!=1: raise ValueError('Unsupported checkpoint format')
        obj=cls(Config(**state['config'])); obj.features=Features.restore(state['features']); obj.cutoff=state['threshold']; obj.best_epoch=state['best_epoch']
        obj.net=TriAuditNet(2*len(obj.features.names),obj.features.text_dim,obj.config)
        obj.net.load_state_dict(torch.load(p/'weights.pt',map_location='cpu',weights_only=True)); obj.net.eval(); return obj
