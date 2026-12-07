"""Threshold selection and independent benchmark metrics."""
import numpy as np
from sklearn.metrics import (roc_auc_score, average_precision_score, f1_score,
    precision_score, recall_score, matthews_corrcoef, precision_recall_curve, brier_score_loss)


def threshold(y, scores):
    p,r,t=precision_recall_curve(y,scores)
    f=2*p[:-1]*r[:-1]/np.maximum(p[:-1]+r[:-1],1e-12)
    return float(t[np.argmax(f)])


def evaluate(y, scores, cutoff):
    y=np.asarray(y); scores=np.asarray(scores)
    if y.shape != scores.shape or set(y.tolist())!={0,1} or not np.isfinite(scores).all() or np.any((scores<0)|(scores>1)):
        raise ValueError('Expected aligned binary labels and finite scores in [0,1]')
    pred=scores>=cutoff
    return dict(auc=float(roc_auc_score(y,scores)),ap=float(average_precision_score(y,scores)),
        f1=float(f1_score(y,pred,zero_division=0)),precision=float(precision_score(y,pred,zero_division=0)),
        recall=float(recall_score(y,pred,zero_division=0)),mcc=float(matthews_corrcoef(y,pred)),brier=float(brier_score_loss(y,scores)))
