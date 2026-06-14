"""Model monitoring and drift diagnostics for finance decision workflows."""

from __future__ import annotations

import numpy as np
import pandas as pd


def population_stability_index(reference, current, bins=10, eps=1e-6):
    """Compute population stability index between reference and current samples."""
    if not isinstance(bins, int) or bins < 2:
        raise ValueError("bins must be an integer >= 2.")
    ref = pd.Series(reference, dtype="float64").dropna()
    cur = pd.Series(current, dtype="float64").dropna()
    if ref.empty or cur.empty:
        raise ValueError("reference and current must contain at least one non-missing value.")

    quantiles = np.linspace(0, 1, bins + 1)
    edges = np.unique(np.quantile(ref, quantiles))
    if len(edges) < 2:
        edges = np.array([ref.min() - 1e-9, ref.max() + 1e-9])
    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_counts = pd.cut(ref, bins=edges, include_lowest=True).value_counts(sort=False)
    cur_counts = pd.cut(cur, bins=edges, include_lowest=True).value_counts(sort=False)
    ref_pct = (ref_counts / ref_counts.sum()).replace(0, eps)
    cur_pct = (cur_counts / cur_counts.sum()).replace(0, eps)
    psi_values = (cur_pct - ref_pct) * np.log(cur_pct / ref_pct)
    return float(psi_values.sum())


def feature_drift_report(reference_df, current_df, features=None, bins=10):
    """Return PSI by feature between reference and current data."""
    reference_df = pd.DataFrame(reference_df)
    current_df = pd.DataFrame(current_df)
    if features is None:
        features = [c for c in reference_df.columns if c in current_df.columns]
    if not features:
        raise ValueError("No common features supplied for drift report.")

    rows = []
    for feature in features:
        if feature not in reference_df.columns or feature not in current_df.columns:
            raise ValueError(f"Feature '{feature}' must exist in both datasets.")
        psi = population_stability_index(reference_df[feature], current_df[feature], bins=bins)
        rows.append({
            "feature": feature,
            "psi": psi,
            "drift_level": classify_psi(psi),
        })
    return pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)


def score_drift_report(reference_scores, current_scores, bins=10):
    """Return PSI for model score drift."""
    psi = population_stability_index(reference_scores, current_scores, bins=bins)
    return {
        "score_psi": psi,
        "drift_level": classify_psi(psi),
        "interpretation": "PSI below 0.10 is often treated as low drift; 0.10-0.25 as moderate; above 0.25 as material. Thresholds should be set by model-risk policy.",
    }


def decision_monitoring_report(y_true, y_score, threshold):
    """Return simple production-style decision monitoring metrics."""
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
    y_true_s = pd.Series(y_true).astype(int)
    scores = pd.Series(y_score, dtype="float64")
    if len(y_true_s) != len(scores):
        raise ValueError("y_true and y_score must have the same length.")
    if threshold < 0 or threshold > 1:
        raise ValueError("threshold must be between 0 and 1.")
    pred = (scores >= threshold).astype(int)
    return {
        "threshold": float(threshold),
        "observations": int(len(y_true_s)),
        "average_score": float(scores.mean()),
        "flagged_rate": float(pred.mean()),
        "event_rate": float(y_true_s.mean()),
        "accuracy": float(accuracy_score(y_true_s, pred)),
        "precision": float(precision_score(y_true_s, pred, zero_division=0)),
        "recall": float(recall_score(y_true_s, pred, zero_division=0)),
        "f1": float(f1_score(y_true_s, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true_s, scores)) if len(set(y_true_s)) == 2 else None,
    }


def classify_psi(psi):
    """Classify PSI magnitude using common monitoring heuristics."""
    if psi < 0.10:
        return "low"
    if psi < 0.25:
        return "moderate"
    return "material"
