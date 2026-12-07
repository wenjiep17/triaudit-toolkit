"""Independently recompute all metrics from the stored per-record predictions."""
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path
import sys
import numpy as np
from triaudit.metrics import threshold,evaluate


def verify(path):
    path=Path(path); predictions=defaultdict(dict)
    with gzip.open(path/'predictions.jsonl.gz','rt',encoding='utf-8') as f:
        for line in f:
            r=json.loads(line); key=(r['dataset'],r['method'],r['split'])
            if r['id'] in predictions[key]: raise ValueError('Duplicate prediction ID')
            predictions[key][r['id']]=(r['label'],r['score'])
    splits={r['dataset']:r for r in map(json.loads,(path/'splits.jsonl').read_text().splitlines())}
    runs=list(csv.DictReader((path/'runs.csv').open()))
    for r in runs:
        key=(r['dataset'],r['method']); part=splits[key[0]]
        assert not set(part['train_ids']) & set(part['validation_ids']+part['test_ids'])
        assert not set(part['validation_ids']) & set(part['test_ids'])
        def unpack(split):
            p=predictions[(*key,split)]; assert set(p)==set(part[split+'_ids'])
            return map(np.array,zip(*p.values()))
        yv,sv=unpack('validation'); yt,st=unpack('test'); cut=threshold(yv,sv)
        assert np.isclose(cut,float(r['threshold']),atol=1e-12)
        for k,v in evaluate(yt,st,cut).items(): assert np.isclose(v,float(r[k]),atol=1e-12),(key,k)
    assert len(predictions)==2*len(runs)
    return len(runs),sum(map(len,predictions.values()))


if __name__=='__main__':
    n,p=verify(sys.argv[1] if len(sys.argv)>1 else 'benchmark/results')
    print(f'Verified {n} runs and {p} validation/test predictions.')
