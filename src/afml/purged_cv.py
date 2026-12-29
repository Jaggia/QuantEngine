"""
Purged K-Fold Cross-Validation (AFML Chapter 7).

Standard K-fold leaks information through overlapping labels and
autocorrelation. Purged K-fold:

1. Removes (purges) labels that overlap with the test set from the training set
2. Adds an embargo period after test set to avoid serial correlation

This gives honest out-of-sample estimates.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold


def get_purge_times(labels: pd.DataFrame, t1_col: str = "t1") -> pd.Series:
    """
    Get the overlap periods for each label.
    Labels overlap if their t1 (hit time) extends into other labels' windows.
    """
    if t1_col not in labels.columns:
        return pd.Series()
    return labels[t1_col]


def purged_kfold(n_splits: int, t1: pd.Series = None, embargo_pct: float = 0.01):
    """
    Custom K-fold that purges overlapping labels and adds embargo.

    Parameters
    ----------
    n_splits : number of folds
    t1 : Series of label end times (index = start, value = end)
    embargo_pct : fraction of total samples to embargo after each test fold

    Yields
    ------
    (train_idx, test_idx) arrays
    """
    kf = KFold(n_splits=n_splits, shuffle=False)

    n = len(t1) if t1 is not None else 0
    embargo_size = int(n * embargo_pct)

    for train_idx, test_idx in kf.split(np.arange(n)):
        if t1 is not None:
            test_end_times = t1.iloc[test_idx]
            test_start = t1.index[test_idx[0]]
            test_end = test_end_times.max()

            if isinstance(test_end, pd.Timestamp):
                embargo_end_idx = (
                    t1.index.searchsorted(test_end, side="right") - 1 + embargo_size
                )
                embargo_end_idx = max(0, embargo_end_idx)
                embargo_end_idx = min(embargo_end_idx, n - 1)
                embargo_end_time = max(test_end, t1.index[embargo_end_idx])
            else:
                embargo_end_time = test_end

            train_start = t1.index[train_idx]
            train_t1 = t1.iloc[train_idx]
            purge_mask = (train_start <= embargo_end_time) & (train_t1 >= test_start)
            purged_train_idx = train_idx[~np.asarray(purge_mask)]

            yield purged_train_idx, test_idx
        else:
            yield train_idx, test_idx
