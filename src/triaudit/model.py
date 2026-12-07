"""Residual encoders, ordered attention, reliability gate and contrastive loss."""
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Config:
    hidden: int = 32
    heads: int = 4
    dropout: float = .15
    temperature: float = .07
    align: float = .3
    orth: float = .1
    use_lds: bool = True
    hierarchical: bool = True
    pooled_cross: bool = False
    quality_gate: bool = True
    modality_dropout: float = .12
    epochs: int = 10
    batch_size: int = 64
    lr: float = .002
    seed: int = 0

    def __post_init__(self):
        if self.hidden < 4 or self.heads < 1 or self.hidden % self.heads or self.epochs < 1 or self.batch_size < 2 or self.temperature <= 0 or self.lr <= 0:
            raise ValueError('Invalid model dimensions or training parameters')
        if min(self.align,self.orth)<0 or not 0<=self.dropout<1 or not 0<=self.modality_dropout<1:
            raise ValueError('Invalid loss weights or dropout')


def safe_mask(mask):
    m=mask.clone(); m[:,0] |= ~m.any(1); return m


class TriAuditNet(nn.Module):
    def __init__(self, numeric_dim, text_dim, cfg):
        super().__init__(); self.cfg=cfg; d=cfg.hidden
        self.num = nn.Linear(numeric_dim,d)
        self.res = nn.Sequential(nn.Linear(d,d),nn.GELU(),nn.Linear(d,d))
        self.norm = nn.LayerNorm(d)
        self.text = nn.Sequential(nn.Linear(text_dim,d),nn.GELU(),nn.LayerNorm(d))
        self.visual = nn.Sequential(nn.Linear(14,d),nn.GELU(),nn.LayerNorm(d))
        self.query = nn.Linear(d,1,bias=False)
        self.self_att = nn.MultiheadAttention(d,cfg.heads,batch_first=True)
        self.cross_t = nn.MultiheadAttention(d,cfg.heads,batch_first=True)
        self.cross_v = nn.MultiheadAttention(d,cfg.heads,batch_first=True)
        self.raw = nn.Linear(3*d,d)
        self.gate = nn.Linear(4*d+(3 if cfg.quality_gate else 0),d)
        self.concat = nn.Linear(3*d,d)
        self.head = nn.Sequential(nn.Linear(d,d),nn.GELU(),nn.Dropout(cfg.dropout),nn.Linear(d,1))
        self.register_buffer('centers',torch.zeros(3,d)); self.register_buffer('seen',torch.zeros(3,dtype=torch.bool))

    def forward(self,n,t,v,tm,vm,q):
        available=q>0
        hn=self.norm(self.num(n)+self.res(self.num(n)))
        ts=self.text(t); vs=self.visual(v)
        a=self.query(ts).squeeze(-1).masked_fill(~safe_mask(tm),-1e9).softmax(1)*tm
        ht=(ts*a.unsqueeze(-1)).sum(1)
        hv=(vs*vm.unsqueeze(-1)).sum(1)/vm.sum(1,keepdim=True).clamp_min(1)
        if self.training and self.cfg.modality_dropout:
            keep=(torch.rand_like(q)>=self.cfg.modality_dropout)&available
            keep |= (~keep.any(1,keepdim=True)) & available
            q=q*keep; available=keep
        h=torch.stack((hn,ht,hv),1)*available.unsqueeze(-1)
        weighted=h*(q.unsqueeze(-1) if self.cfg.quality_gate else 1.)
        flat=weighted.flatten(1)
        if self.cfg.hierarchical:
            z,att=self.self_att(weighted,weighted,weighted,key_padding_mask=~safe_mask(available),need_weights=True)
            z=(weighted+z)*available.unsqueeze(-1)
            base=z[:,0:1]; base=torch.where(available[:,0,None,None],base,z.sum(1,keepdim=True)/available.sum(1)[:,None,None].clamp_min(1))
            if self.cfg.pooled_cross:
                tk,vk=z[:,1:2],z[:,2:3]; tmask,vmask=available[:,1:2],available[:,2:3]
            else:
                tk,vk=ts+z[:,1:2],vs+z[:,2:3]; tmask=tm&available[:,1:2]; vmask=vm&available[:,2:3]
                if self.cfg.quality_gate: tk,vk=tk*q[:,1,None,None],vk*q[:,2,None,None]
            nt,_=self.cross_t(base,tk,tk,key_padding_mask=~safe_mask(tmask),need_weights=False)
            nt=base+nt*available[:,1,None,None]
            nv,_=self.cross_v(nt,vk,vk,key_padding_mask=~safe_mask(vmask),need_weights=False)
            fused=(nt+nv*available[:,2,None,None]).squeeze(1)
            gate=torch.sigmoid(self.gate(torch.cat((flat,fused,q),1) if self.cfg.quality_gate else torch.cat((flat,fused),1)))
            out=gate*fused+(1-gate)*self.raw(flat)
        else:
            out=self.concat(flat); gate=torch.zeros_like(out); att=torch.zeros((len(n),3,3),device=n.device)
        return self.head(out).squeeze(1),h,a,gate,att,available

    @torch.no_grad()
    def update_centers(self,h,y,available,momentum=.95):
        for m in range(3):
            valid=(y==0)&available[:,m]
            if valid.any():
                avg=h[valid,m].mean(0)
                self.centers[m].copy_(momentum*self.centers[m]+(1-momentum)*avg if self.seen[m] else avg)
                self.seen[m]=True

    def loss(self, output, y, pos_weight):
        logits,h,_,_,_,available=output
        bce=F.binary_cross_entropy_with_logits(logits,y,pos_weight=pos_weight)
        align=[]; orth=[]
        for a,b in ((0,1),(0,2),(1,2)):
            both=available[:,a]&available[:,b]
            pos=both&(y==1); neg=available[:,b]&(y==0)
            if pos.any() and neg.any():
                anchor=F.normalize(h[pos,a],dim=1); positive=F.normalize(h[pos,b],dim=1)
                negatives=F.normalize(h[neg,b],dim=1)
                scores=torch.cat(((anchor*positive).sum(1,keepdim=True),anchor@negatives.T),1)/self.cfg.temperature
                align.append(F.cross_entropy(scores,torch.zeros(len(scores),dtype=torch.long,device=y.device)))
            if both.any():
                aa=F.normalize(h[both,a],dim=1); bb=F.normalize(h[both,b],dim=1)
                orth.append((aa.T@bb/both.sum()).square().sum())
        zero=logits.sum()*0
        la=torch.stack(align).mean() if align else zero
        lo=torch.stack(orth).sum() if orth else zero
        return bce+self.cfg.align*la+self.cfg.orth*lo
