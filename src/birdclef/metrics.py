"""Macro ROC-AUC, the competition metric."""

import numpy as np
from sklearn.metrics import roc_auc_score


def macro_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Mean ROC-AUC over species, for (windows, species) label and score arrays.

    ROC-AUC is undefined for a species without both positive and negative windows, so those
    species are left out, as in the competition metric. Returns 0.0 if no species is left.
    """
    y_true = np.asarray(y_true)
    n_pos = y_true.sum(axis=0)
    scored = (n_pos > 0) & (n_pos < len(y_true))
    if not scored.any():
        return 0.0
    return float(roc_auc_score(y_true[:, scored], np.asarray(y_score)[:, scored], average="macro"))
