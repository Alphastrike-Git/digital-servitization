# -*- coding: utf-8 -*-
import numpy as np
from sklearn.metrics import (accuracy_score, cohen_kappa_score, confusion_matrix,
                             f1_score, precision_score, recall_score)


def _per_class(y, preds, k):
    labels = list(range(k))
    prec = precision_score(y, preds, labels=labels, average=None, zero_division=0)
    rec = recall_score(y, preds, labels=labels, average=None, zero_division=0)
    f1 = f1_score(y, preds, labels=labels, average=None, zero_division=0)
    return prec, rec, f1


def summarize(y, preds, k):
    labels = list(range(k))
    conf = confusion_matrix(y, preds, labels=labels)
    prec, rec, f1 = _per_class(y, preds, k)
    out = {
        "accuracy": float(accuracy_score(y, preds)),
        "macro_f1": float(f1_score(y, preds, average="macro", zero_division=0)),
        "qwk": float(cohen_kappa_score(y, preds, weights="quadratic")),
        "confusion": conf.tolist(),
    }
    for i in range(k):
        out[f"precision_{i}"] = float(prec[i])
        out[f"recall_{i}"] = float(rec[i])
        out[f"f1_{i}"] = float(f1[i])
    return out


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    k = logits.shape[-1]
    return summarize(labels, np.argmax(logits, axis=-1), k)
