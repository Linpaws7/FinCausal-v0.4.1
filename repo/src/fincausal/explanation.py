"""Lightweight explanation utilities for finance model-review workflows."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score


def _positive_class_scores(model, X):
    """Return a 1-D risk/probability score for the positive class."""
    if not hasattr(model, "predict_proba"):
        raise ValueError("model must support predict_proba for roc_auc scoring.")
    scores = model.predict_proba(X)
    scores = np.asarray(scores)
    if scores.ndim == 2:
        if scores.shape[1] < 2:
            return scores[:, 0]
        return scores[:, 1]
    return scores.ravel()


def _score_model(model, X, y, scoring):
    """Small scoring adapter that avoids scikit-learn estimator-tag issues."""
    if callable(scoring):
        return float(scoring(model, X, y))

    scoring = "roc_auc" if scoring is None else str(scoring)

    if scoring in {"roc_auc", "auc"}:
        return float(roc_auc_score(y, _positive_class_scores(model, X)))
    if scoring == "accuracy":
        return float(accuracy_score(y, model.predict(X)))
    if scoring == "f1":
        return float(f1_score(y, model.predict(X), zero_division=0))

    raise ValueError(
        "Unsupported scoring value. Use 'roc_auc', 'accuracy', 'f1', or a callable."
    )


def permutation_importance_summary(model, X, y, scoring="roc_auc", n_repeats=5, random_state=42):
    """Return a model-agnostic permutation-importance table.

    This implementation deliberately avoids ``sklearn.inspection.permutation_importance``
    because custom finance estimators can be misclassified by scikit-learn's
    estimator tags across versions. It works with FinCausal's 1-D risk-score
    ``predict_proba`` convention and with standard sklearn classifiers.

    Parameters
    ----------
    model : estimator
        Fitted estimator with ``predict`` and/or ``predict_proba``.
    X : array-like or pandas.DataFrame
        Feature matrix.
    y : array-like
        Binary target labels.
    scoring : {'roc_auc', 'accuracy', 'f1'} or callable, default='roc_auc'
        Metric used to measure score degradation after permutation.
    n_repeats : int, default=5
        Number of random shuffles per feature.
    random_state : int, default=42
        Random seed.
    """
    if not isinstance(n_repeats, int) or n_repeats < 1:
        raise ValueError("n_repeats must be an integer >= 1.")

    X_df = pd.DataFrame(X).copy()
    if X_df.empty:
        raise ValueError("X must not be empty.")

    y_arr = np.asarray(y)
    rng = np.random.default_rng(random_state)
    baseline = _score_model(model, X_df, y_arr, scoring)

    rows = []
    for feature in X_df.columns:
        drops = []
        for _ in range(n_repeats):
            X_perm = X_df.copy()
            X_perm[feature] = rng.permutation(X_perm[feature].to_numpy())
            permuted = _score_model(model, X_perm, y_arr, scoring)
            drops.append(baseline - permuted)
        rows.append(
            {
                "feature": str(feature),
                "importance_mean": float(np.mean(drops)),
                "importance_std": float(np.std(drops, ddof=0)),
                "baseline_score": float(baseline),
                "scoring": "callable" if callable(scoring) else str(scoring),
            }
        )

    out = pd.DataFrame(rows)
    return out.sort_values("importance_mean", ascending=False).reset_index(drop=True)


def decision_reason_codes(row, reference, features=None, top_n=5):
    """Create simple reason codes using deviation from a reference population.

    The result identifies which features are furthest from the reference median,
    measured in reference standard deviations. This is intentionally simple and
    transparent for demos and audit notes.
    """
    if not isinstance(top_n, int) or top_n < 1:
        raise ValueError("top_n must be an integer >= 1.")
    ref = pd.DataFrame(reference).copy()
    if ref.empty:
        raise ValueError("reference must not be empty.")
    row_s = pd.Series(row)
    if features is None:
        features = [c for c in ref.columns if c in row_s.index]
    if not features:
        raise ValueError("No usable features found for reason codes.")

    med = ref[features].median(numeric_only=True)
    std = ref[features].std(numeric_only=True).replace(0, np.nan)
    values = row_s[features].astype(float)
    z = ((values - med) / std).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    out = pd.DataFrame({
        "feature": features,
        "value": values.values,
        "reference_median": med.values,
        "standardized_deviation": z.values,
        "absolute_deviation": np.abs(z.values),
    })
    return out.sort_values("absolute_deviation", ascending=False).head(top_n).reset_index(drop=True)
