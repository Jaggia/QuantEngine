"""
Feature Importance: MDI and MDA (AFML Chapter 8).

MDI (Mean Decrease Impurity): Built into tree-based models.
  Measures how much each feature reduces impurity across all trees.

MDA (Mean Decrease Accuracy): Out-of-sample test.
  Shuffles each feature and measures accuracy drop.
  More honest than MDI — tests if removing the feature actually hurts.

Both should be computed on purged CV folds.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score


def mean_decrease_impurity(model, feature_names=None):
    """
    Extract MDI from a fitted tree-based model (RF, XGBoost).
    """
    if hasattr(model, "feature_importances_"):
        imp = model.feature_importances_
    else:
        raise ValueError("Model doesn't support feature_importances_")

    if feature_names is None:
        feature_names = [f"f{i}" for i in range(len(imp))]

    return pd.Series(imp, index=feature_names).sort_values(ascending=False)


def mean_decrease_accuracy(
    model,
    X_test,
    y_test,
    feature_names=None,
    n_repeats=10,
    random_state=42,
):
    """
    Compute seeded repeated MDA by shuffling each feature.

    The returned Series contains mean accuracy decreases. Its ``attrs["std"]``
    holds the corresponding standard deviations without breaking callers that
    expect a Series.
    """
    if n_repeats < 1:
        raise ValueError("n_repeats must be at least 1")
    if feature_names is None:
        feature_names = X_test.columns.tolist()

    baseline_acc = accuracy_score(y_test, model.predict(X_test))
    rng = np.random.default_rng(random_state)
    mda_means = {}
    mda_stds = {}

    for feature in feature_names:
        decreases = []
        for _ in range(n_repeats):
            X_shuffled = X_test.copy()
            X_shuffled[feature] = rng.permutation(X_shuffled[feature].to_numpy())
            shuffled_acc = accuracy_score(y_test, model.predict(X_shuffled))
            decreases.append(baseline_acc - shuffled_acc)
        mda_means[feature] = float(np.mean(decreases))
        mda_stds[feature] = float(np.std(decreases))

    result = pd.Series(mda_means).sort_values(ascending=False)
    result.attrs["std"] = pd.Series(mda_stds).reindex(result.index)
    result.attrs["n_repeats"] = n_repeats
    result.attrs["random_state"] = random_state
    return result
