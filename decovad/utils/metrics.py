import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def compute_ap(y_true, y_score):
    y_true = _flatten(y_true)
    y_score = _flatten(y_score)
    if len(np.unique(y_true)) < 2:
        return 0.0
    return float(average_precision_score(y_true, y_score)) * 100.0


def compute_auc(y_true, y_score):
    y_true = _flatten(y_true)
    y_score = _flatten(y_score)
    if len(np.unique(y_true)) < 2:
        return 0.0
    return float(roc_auc_score(y_true, y_score)) * 100.0


def _flatten(x):
    if isinstance(x, list):
        return np.concatenate([np.asarray(v).reshape(-1) for v in x])
    return np.asarray(x).reshape(-1)
