from __future__ import annotations
from sklearn.metrics import f1_score, confusion_matrix

def macro_f1(y_true, y_pred) -> float:
    return float(f1_score(y_true, y_pred, average="macro"))

def conf_mat(y_true, y_pred, labels=None):
    return confusion_matrix(y_true, y_pred, labels=labels)
