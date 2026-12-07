"""Comparable train-only baselines using the same input representation."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from .data import Features


class Baseline:
    def __init__(self,kind='all_logistic',seed=0): self.kind=kind; self.seed=seed
    def _matrix(self,rows):
        (n,t,v,tm,vm,q),_=self.features.transform(rows)
        text=t.sum(1)/np.maximum(tm.sum(1,keepdims=True),1)
        visual=v.sum(1)/np.maximum(vm.sum(1,keepdims=True),1)
        parts={'numeric':n,'text':text,'layout':visual}
        choices={'numeric':('numeric',),'text':('text',),'layout':('layout',),'num_text':('numeric','text'),'num_layout':('numeric','layout'),'text_layout':('text','layout'),'all_logistic':tuple(parts),'all_forest':tuple(parts)}
        return np.concatenate([parts[k] for k in choices[self.kind]],axis=1)
    def fit(self,train):
        self.features=Features().fit(train)
        self.model=RandomForestClassifier(n_estimators=60,min_samples_leaf=3,class_weight='balanced',random_state=self.seed,n_jobs=1) if self.kind=='all_forest' else LogisticRegression(class_weight='balanced',max_iter=500,random_state=self.seed)
        self.model.fit(self._matrix(train),[r['label'] for r in train]); return self
    def predict_proba(self,rows): return self.model.predict_proba(self._matrix(rows))[:,1]
