"""Command-line entry points."""
import argparse,json,torch
from .data import read_jsonl,write_jsonl,temporal_split
from .synthetic import generate,SCENARIOS
from .domains import DOMAINS,edgar_join
from .model import Config
from .estimator import TriAudit
from .benchmark import run,score_external


def main(argv=None):
    p=argparse.ArgumentParser(prog='triaudit'); p.add_argument('--threads',type=int,default=1); sub=p.add_subparsers(dest='cmd',required=True)
    g=sub.add_parser('generate'); g.add_argument('output'); g.add_argument('--domain',choices=DOMAINS,default='finance'); g.add_argument('--scenario',choices=SCENARIOS,default='standard'); g.add_argument('--size',type=int,default=800); g.add_argument('--seed',type=int,default=0)
    t=sub.add_parser('train'); t.add_argument('data'); t.add_argument('model'); t.add_argument('--train-end',type=int,default=2015); t.add_argument('--valid-end',type=int,default=2017); t.add_argument('--epochs',type=int,default=10); t.add_argument('--seed',type=int,default=0)
    s=sub.add_parser('predict'); s.add_argument('model'); s.add_argument('data'); s.add_argument('output'); s.add_argument('--explain',action='store_true')
    b=sub.add_parser('benchmark'); b.add_argument('output'); b.add_argument('--seeds',nargs='+',type=int,default=[0,1,2]); b.add_argument('--size',type=int,default=800); b.add_argument('--epochs',type=int,default=8); b.add_argument('--quick',action='store_true')
    e=sub.add_parser('edgar-join'); e.add_argument('filings'); e.add_argument('enforcement'); e.add_argument('output'); e.add_argument('--as-of-year',type=int)
    x=sub.add_parser('score'); x.add_argument('data'); x.add_argument('validation'); x.add_argument('test'); x.add_argument('--train-end',type=int,default=2015); x.add_argument('--valid-end',type=int,default=2017)
    a=p.parse_args(argv); torch.set_num_threads(a.threads)
    if a.cmd=='generate': write_jsonl(a.output,generate(a.domain,a.size,a.seed,a.scenario))
    elif a.cmd=='train':
        tr,va,_=temporal_split(read_jsonl(a.data),a.train_end,a.valid_end); m=TriAudit(Config(epochs=a.epochs,seed=a.seed)).fit(tr,va); m.save(a.model); print(json.dumps({'threshold':m.cutoff,'best_epoch':m.best_epoch}))
    elif a.cmd=='predict':
        m=TriAudit.load(a.model); rows=read_jsonl(a.data)
        write_jsonl(a.output,m.explain(rows) if a.explain else [dict(id=r['id'],score=float(s),flag=bool(s>=m.cutoff)) for r,s in zip(rows,m.predict_proba(rows))])
    elif a.cmd=='benchmark': run(a.output,a.seeds,a.size,a.epochs,a.quick)
    elif a.cmd=='edgar-join': write_jsonl(a.output,edgar_join(read_jsonl(a.filings),read_jsonl(a.enforcement),a.as_of_year))
    elif a.cmd=='score':
        def mapping(path):
            rows=read_jsonl(path); result={r['id']:r['score'] for r in rows}
            if len(rows)!=len(result): raise ValueError('Duplicate prediction IDs')
            return result
        print(json.dumps(score_external(read_jsonl(a.data),mapping(a.validation),mapping(a.test),a.train_end,a.valid_end),indent=2))

if __name__=='__main__': main()
