"""Evaluate a separate numeric model using the benchmark protocol."""
from triaudit.synthetic import generate
from triaudit.data import temporal_split
from triaudit.baselines import Baseline
from triaudit.benchmark import score_external

rows=generate('finance',800,0)
train,valid,test=temporal_split(rows,2015,2017)
model=Baseline('numeric').fit(train)
print(score_external(rows,dict(zip((r['id'] for r in valid),model.predict_proba(valid))),dict(zip((r['id'] for r in test),model.predict_proba(test)))))
