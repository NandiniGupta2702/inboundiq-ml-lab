"""Measure binary delay classification at a fixed decision threshold."""

import numpy as np
from sklearn.metrics import (
    accuracy_score, auc, confusion_matrix, f1_score, precision_recall_curve, precision_score, recall_score,
    roc_auc_score,
)


def classification_scores(actual, probability, threshold=.5):
    prediction = np.asarray(probability) >= threshold
    tn, fp, fn, tp = confusion_matrix(actual, prediction, labels=[0, 1]).ravel()
    roc, pr = np.nan, np.nan
    if len(np.unique(actual)) == 2:
        precision, recall, _ = precision_recall_curve(actual, probability)
        roc, pr = roc_auc_score(actual, probability), auc(recall, precision)
    return dict(accuracy=accuracy_score(actual, prediction), precision=precision_score(actual, prediction, zero_division=0),
                recall=recall_score(actual, prediction, zero_division=0), f1=f1_score(actual, prediction, zero_division=0),
                roc_auc=roc, pr_auc=pr, tn=tn, fp=fp, fn=fn, tp=tp)
