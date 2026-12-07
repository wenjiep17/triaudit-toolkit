"""Document schema, chronological partitions and train-only feature transforms."""
from __future__ import annotations
import json
import re
from collections import defaultdict
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, allow_nan=False) + "\n")


def validate(rows, labelled=False):
    ids = set()
    for r in rows:
        if not isinstance(r['id'], str) or not r['id'] or r['id'] in ids:
            raise ValueError('Record IDs must be unique nonempty strings')
        ids.add(r['id'])
        if not isinstance(r['year'], int):
            raise ValueError('year must be an integer')
        if labelled and r.get('label') not in (0, 1):
            raise ValueError('Binary labels required')
        if not isinstance(r.get('group', 'all'), str):
            raise ValueError('group must be a string')
        for val in r.get('numeric', {}).values():
            if val is not None and not np.isfinite(float(val)):
                raise ValueError('Use null for missing numeric values')
        if not isinstance(r.get('text', ''), str):
            raise ValueError('text must be a string')
        for page in r.get('pages', []):
            q = float(page.get('quality', 1.0))
            if not 0 <= q <= 1:
                raise ValueError('quality must be in [0,1]')
            for b in page['boxes'].values():
                a = np.asarray(b, dtype=float)
                if a.shape != (4,) or not np.all((a >= 0) & (a <= 1)) or a[0] > a[2] or a[1] > a[3]:
                    raise ValueError('Invalid normalized bounding box')
        if not (any(v is not None for v in r.get('numeric', {}).values()) or r.get('text', '').strip() or any(p['boxes'] and p.get('quality', 1)>0 for p in r.get('pages', []))):
            raise ValueError('At least one usable modality is required')
    return rows


def temporal_split(rows, train_end, valid_end):
    validate(rows, True)
    if train_end >= valid_end:
        raise ValueError('Invalid chronological boundaries')
    parts = tuple([r for r in rows if pred(r['year'])] for pred in (
        lambda y: y <= train_end, lambda y: train_end < y <= valid_end, lambda y: y > valid_end))
    for part in parts:
        if {r['label'] for r in part} != {0, 1}:
            raise ValueError('Each partition must contain both classes')
    return parts


def chunks(text, width=48, stride=24, limit=12):
    words = list(re.finditer(r'\S+', text))
    spans = []
    for i in range(0, len(words), stride):
        end = min(i+width, len(words))
        spans.append((words[i].start(), words[end-1].end()))
        if end == len(words) or len(spans) == limit:
            break
    return spans


class Features:
    def __init__(self, text_dim=96, max_chunks=12, max_pages=5, use_lds=True):
        self.text_dim, self.max_chunks, self.max_pages, self.use_lds = text_dim, max_chunks, max_pages, use_lds
        self.vectorizer = HashingVectorizer(n_features=text_dim, alternate_sign=False, ngram_range=(1,2), norm='l2')

    def fit(self, rows):
        validate(rows, True)
        self.names = sorted({k for r in rows for k in r.get('numeric', {})})
        if not self.names:
            raise ValueError('Training requires numeric feature schema')
        x = np.array([[float(r['numeric'][k]) if r.get('numeric', {}).get(k) is not None else np.nan for k in self.names] for r in rows])
        self.mean = np.array([np.mean(c[np.isfinite(c)]) if np.isfinite(c).any() else 0. for c in x.T])
        self.scale = np.array([max(np.std(c[np.isfinite(c)]), 1e-6) if np.isfinite(c).any() else 1. for c in x.T])
        buckets = defaultdict(list)
        for r in rows:
            if r['label'] != 0:
                continue
            for p in r.get('pages', []):
                if p.get('quality', 1) < .5:
                    continue
                for key, box in p['boxes'].items():
                    for group in ('*', 'group:'+r.get('group','all')):
                        buckets[(group, str(p.get('kind','page')), key)].append(box)
        self.templates = {json.dumps(k): np.mean(v, axis=0).tolist() for k,v in buckets.items()}
        return self

    def layout(self, page, group):
        distances = {}
        boxes = page['boxes']
        for key,b in boxes.items():
            suffix = (str(page.get('kind','page')), key)
            ref = self.templates.get(json.dumps(('group:'+group,*suffix)), self.templates.get(json.dumps(('*',*suffix))))
            if ref is not None:
                distances[key] = float(np.linalg.norm(np.asarray(b)-ref))
        lds = float(np.mean(list(distances.values()))) if distances else 0.
        a = np.asarray(list(boxes.values()), dtype=float).reshape(-1,4)
        w, h = a[:,2]-a[:,0], a[:,3]-a[:,1]
        geom = np.r_[a.mean(0), a.std(0), w.mean(), h.mean(), (w*h).mean(), np.log1p(len(a)), lds if self.use_lds else 0., len(distances)/len(a)] if len(a) else np.zeros(14)
        return geom, lds, distances

    def transform(self, rows):
        validate(rows)
        n = len(rows)
        numeric = np.zeros((n,len(self.names)*2), np.float32)
        text = np.zeros((n,self.max_chunks,self.text_dim), np.float32)
        visual = np.zeros((n,self.max_pages,14), np.float32)
        tm, vm = np.zeros(text.shape[:2],bool), np.zeros(visual.shape[:2],bool)
        quality = np.zeros((n,3),np.float32)
        meta = []
        for i,r in enumerate(rows):
            values = r.get('numeric', {})
            present = np.array([values.get(k) is not None for k in self.names])
            x = np.array([float(values[k]) if p else self.mean[j] for j,(k,p) in enumerate(zip(self.names,present))])
            numeric[i] = np.r_[np.clip((x-self.mean)/self.scale,-12,12),present]
            quality[i,0] = present.mean()
            s = r.get('text',''); spans = chunks(s,limit=self.max_chunks)
            if spans:
                text[i,:len(spans)] = self.vectorizer.transform([s[a:b] for a,b in spans]).toarray()
                tm[i,:len(spans)] = True; quality[i,1] = 1.
            pages = []
            for j,p in enumerate(r.get('pages', [])):
                q = float(p.get('quality',1))
                if not p['boxes'] or q == 0:
                    continue
                geom,lds,dist = self.layout(p,r.get('group','all'))
                pages.append((j,geom,lds,dist,q))
            if self.use_lds:
                pages.sort(key=lambda p:p[2]*p[4],reverse=True)
            pages = pages[:self.max_pages]
            for j,(_,geom,_,_,q) in enumerate(pages):
                visual[i,j] = geom*q; vm[i,j] = True
            if pages:
                quality[i,2] = np.mean([p[4] for p in pages])
            meta.append({'spans':spans,'pages':[(j,lds,dist,q) for j,_,lds,dist,q in pages]})
        if np.any(quality.max(1)==0):
            raise ValueError('No known usable features for a record')
        return (numeric,text,visual,tm,vm,quality),meta

    def state(self):
        return dict(text_dim=self.text_dim,max_chunks=self.max_chunks,max_pages=self.max_pages,use_lds=self.use_lds,names=self.names,mean=self.mean.tolist(),scale=self.scale.tolist(),templates=self.templates)

    @classmethod
    def restore(cls, state):
        obj = cls(**{k:state[k] for k in ('text_dim','max_chunks','max_pages','use_lds')})
        obj.names=state['names']; obj.mean=np.array(state['mean']); obj.scale=np.array(state['scale']); obj.templates=state['templates']
        return obj
