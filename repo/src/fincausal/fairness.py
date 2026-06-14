"""Customer-impact and fairness-style checks for decision policies."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from .cost import CostMatrix
from .validation import ensure_binary_target


def segment_fairness_report(y_true, y_pred, segment, cost_matrix=None):
    """Compute decision-policy metrics by customer segment.

    This is a governance/customer-impact report. It is not a legal fairness
    certification and does not infer protected-class status.
    """
    ensure_binary_target(y_true)
    y_true_s = pd.Series(y_true).reset_index(drop=True).astype(int)
    y_pred_s = pd.Series(y_pred).reset_index(drop=True).astype(int)
    segment_s = pd.Series(segment).reset_index(drop=True)

    if len(y_true_s) != len(y_pred_s) or len(y_true_s) != len(segment_s):
        raise ValueError("y_true, y_pred, and segment must have the same length.")
    if segment_s.isna().any():
        raise ValueError("segment contains missing values.")
    if not set(y_pred_s.dropna().unique()).issubset({0, 1}):
        raise ValueError("y_pred must be binary with values 0/1.")

    if cost_matrix is None:
        cost_matrix = CostMatrix(false_positive=0, false_negative=0)
    elif isinstance(cost_matrix, dict):
        cost_matrix = CostMatrix.from_dict(cost_matrix)
    elif not isinstance(cost_matrix, CostMatrix):
        raise TypeError("cost_matrix must be None, dict, or CostMatrix.")

    df = pd.DataFrame({"actual": y_true_s, "predicted": y_pred_s, "segment": segment_s})
    rows = []
    for value, group in df.groupby("segment", observed=True):
        tn, fp, fn, tp = confusion_matrix(group["actual"], group["predicted"], labels=[0, 1]).ravel()
        total = int(tn + fp + fn + tp)
        flagged = int(fp + tp)
        default_count = int(fn + tp)
        non_default_count = int(tn + fp)
        rows.append({
            "segment": value,
            "customers": total,
            "event_rate": default_count / total if total else 0.0,
            "flagged_rate": flagged / total if total else 0.0,
            "precision": tp / (tp + fp) if (tp + fp) else 0.0,
            "recall": tp / (tp + fn) if (tp + fn) else 0.0,
            "false_positive_rate": fp / non_default_count if non_default_count else 0.0,
            "false_negative_rate": fn / default_count if default_count else 0.0,
            "true_negatives": int(tn),
            "false_positives": int(fp),
            "false_negatives": int(fn),
            "true_positives": int(tp),
            "total_cost": float(fp * cost_matrix.false_positive + fn * cost_matrix.false_negative + tp * cost_matrix.true_positive + tn * cost_matrix.true_negative),
        })
    return pd.DataFrame(rows)


def disparity_summary(report, rate_columns=None):
    """Summarize max/min disparities for rate columns in a segment report."""
    if rate_columns is None:
        rate_columns = ["flagged_rate", "false_positive_rate", "false_negative_rate", "precision", "recall"]
    df = pd.DataFrame(report)
    rows = []
    for col in rate_columns:
        if col not in df.columns:
            raise ValueError(f"Column '{col}' not found in report.")
        min_value = float(df[col].min())
        max_value = float(df[col].max())
        rows.append({
            "metric": col,
            "min": min_value,
            "max": max_value,
            "difference": max_value - min_value,
            "ratio_max_min": max_value / min_value if min_value > 0 else np.inf,
        })
    return pd.DataFrame(rows)
