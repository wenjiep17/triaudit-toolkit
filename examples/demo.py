import json
import torch
from triaudit import Config, TriAudit, temporal_split
from triaudit.synthetic import generate
from triaudit.metrics import evaluate

torch.set_num_threads(1)
train,valid,test=temporal_split(generate('valuation',800,0),2015,2017)
model=TriAudit(Config(epochs=8)).fit(train,valid)
print(json.dumps(evaluate([r['label'] for r in test],model.predict_proba(test),model.cutoff),indent=2))
print(json.dumps(model.explain(test[:1]),indent=2))
