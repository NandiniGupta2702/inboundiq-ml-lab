"""Measure held-out regression errors in the target's original units."""

import numpy as np
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error


def regression_scores(actual, prediction, *, case_volume=False):
    scores = dict(mae=mean_absolute_error(actual, prediction), rmse=root_mean_squared_error(actual, prediction),
                  r2=r2_score(actual, prediction) if len(actual) > 1 else np.nan)
    if case_volume:
        errors = np.asarray(prediction) - np.asarray(actual)
        total = np.asarray(actual).sum()
        scores.update(wmape=np.abs(errors).sum() / total if total else np.nan, bias=errors.mean())
    return scores
