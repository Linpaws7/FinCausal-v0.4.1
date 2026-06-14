"""Calibration checks for finance decision-risk models."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss

from .validation import ensure_binary_target


def _validate_scores(y_true, y_score):
    ensure_binary_target(y_true)
    y_true_s = pd.Series(y_true).reset_index(drop=True)
    scores = pd.Series(y_score, dtype="float64").reset_index(drop=True)
    if len(y_true_s) != len(scores):
        raise ValueError("y_true and y_score must have the same length.")
    if scores.isna().any():
        raise ValueError("y_score contains missing values.")
    if ((scores < 0) | (scores > 1)).any():
        raise ValueError("y_score must contain probabilities between 0 and 1.")
    return y_true_s, scores


def calibration_table(y_true, y_score, n_bins=10, strategy="quantile"):
    """Return a bin-level calibration table.

    Parameters
    ----------
    y_true : array-like
        Binary observed outcomes.
    y_score : array-like
        Predicted probabilities for class 1.
    n_bins : int, default=10
        Number of calibration bins.
    strategy : {"quantile", "uniform"}, default="quantile"
        Quantile bins create similarly sized groups. Uniform bins use equal-width
        probability intervals.
    """
    if not isinstance(n_bins, int) or n_bins < 2:
        raise ValueError("n_bins must be an integer >= 2.")
    if strategy not in {"quantile", "uniform"}:
        raise ValueError("strategy must be 'quantile' or 'uniform'.")

    y_true_s, scores = _validate_scores(y_true, y_score)
    df = pd.DataFrame({"actual": y_true_s.astype(int), "score": scores})

    if strategy == "quantile":
        df["bin"] = pd.qcut(df["score"], q=n_bins, duplicates="drop")
    else:
        edges = np.linspace(0, 1, n_bins + 1)
        df["bin"] = pd.cut(df["score"], bins=edges, include_lowest=True)

    table = (
        df.groupby("bin", observed=True)
        .agg(
            observations=("actual", "size"),
            average_predicted_risk=("score", "mean"),
            observed_event_rate=("actual", "mean"),
        )
        .reset_index()
    )
    table["calibration_gap"] = table["average_predicted_risk"] - table["observed_event_rate"]
    table["absolute_calibration_gap"] = table["calibration_gap"].abs()
    return table


def expected_calibration_error(y_true, y_score, n_bins=10, strategy="quantile"):
    """Return weighted expected calibration error."""
    table = calibration_table(y_true, y_score, n_bins=n_bins, strategy=strategy)
    weight = table["observations"] / table["observations"].sum()
    return float((weight * table["absolute_calibration_gap"]).sum())


def calibration_summary(y_true, y_score, n_bins=10, strategy="quantile"):
    """Return calibration metrics and the underlying calibration table."""
    y_true_s, scores = _validate_scores(y_true, y_score)
    table = calibration_table(y_true_s, scores, n_bins=n_bins, strategy=strategy)
    ece = expected_calibration_error(y_true_s, scores, n_bins=n_bins, strategy=strategy)
    brier = float(brier_score_loss(y_true_s, scores))
    return {
        "brier_score": brier,
        "expected_calibration_error": ece,
        "n_bins": int(len(table)),
        "strategy": strategy,
        "table": table,
        "interpretation": "Lower Brier score and lower expected calibration error indicate better probability calibration.",
    }
