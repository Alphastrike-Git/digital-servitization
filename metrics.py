# -*- coding: utf-8 -*-
"""Metrics used by train_lora_cls.py."""
from sklearn.metrics import (accuracy_score, cohen_kappa_score, f1_score,
                             precision_recall_fscore_support, roc_auc_score)
import numpy as np


def summarize(y_true, y_pred, n_classes=2):
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    p, r, f, s = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(n_classes)), zero_division=0)
    out = {
        "n": int(len(y_true)),
        "acc": float(accuracy_score(y_true, y_pred)),
        "qwk": float(cohen_kappa_score(y_true, y_pred, weights="quadratic")),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "precision_pos": float(p[1]) if n_classes > 1 else None,
        "recall_pos": float(r[1]) if n_classes > 1 else None,
        "f1_pos": float(f[1]) if n_classes > 1 else None,
    }
    return out
