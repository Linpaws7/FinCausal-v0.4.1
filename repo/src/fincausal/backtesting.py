"""Validation and backtesting helpers for finance decision policies."""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

from .cost import CostMatrix
from .decision import CostSensitiveClassifier


def train_validation_test_split(X, y, test_size=0.20, validation_size=0.20, random_state=42, stratify=True):
    """Create train/validation/test splits for threshold optimisation workflows."""
    if test_size <= 0 or test_size >= 1:
        raise ValueError("test_size must be between 0 and 1.")
    if validation_size <= 0 or validation_size >= 1:
        raise ValueError("validation_size must be between 0 and 1.")
    if test_size + validation_size >= 1:
        raise ValueError("test_size + validation_size must be less than 1.")

    strat = y if stratify else None
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=strat
    )
    val_fraction_of_temp = validation_size / (1 - test_size)
    strat_temp = y_temp if stratify else None
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_fraction_of_temp, random_state=random_state, stratify=strat_temp
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def threshold_validation_backtest(
    X_train,
    y_train,
    X_val,
    y_val,
    X_test,
    y_test,
    cost_matrix=None,
    base_model=None,
    baseline_threshold=0.5,
    **constraints,
):
    """Fit on train, optimise threshold on validation, evaluate on unseen test."""
    if cost_matrix is None:
        cost_matrix = CostMatrix(false_positive=100, false_negative=5000)
    clf = CostSensitiveClassifier(base_model=base_model, cost_matrix=cost_matrix, threshold=baseline_threshold)
    clf.fit(X_train, y_train)
    optimisation = clf.optimize_threshold(X_val, y_val, **constraints)
    baseline = clf.loss_report(X_test, y_test, threshold=baseline_threshold)
    optimised = clf.loss_report(X_test, y_test)
    return {
        "model": clf,
        "optimization": optimisation,
        "baseline_test_report": baseline,
        "optimized_test_report": optimised,
        "test_cost_savings": baseline["total_cost"] - optimised["total_cost"],
        "test_savings_percent": ((baseline["total_cost"] - optimised["total_cost"]) / baseline["total_cost"] * 100) if baseline["total_cost"] else 0.0,
    }


def rolling_period_backtest(data, date_col, target_col, feature_cols, train_periods=2, test_periods=1, period_freq="Q", cost_matrix=None, **constraints):
    """Run a simple rolling-period threshold backtest on time-indexed data.

    Periods are formed with pandas period frequency such as "M", "Q", or "Y".
    Each fold trains on `train_periods` consecutive periods and tests on the next
    `test_periods` periods.
    """
    df = pd.DataFrame(data).copy()
    for col in [date_col, target_col, *feature_cols]:
        if col not in df.columns:
            raise ValueError(f"Column '{col}' not found.")
    if train_periods < 1 or test_periods < 1:
        raise ValueError("train_periods and test_periods must be >= 1.")

    df["_period"] = pd.to_datetime(df[date_col]).dt.to_period(period_freq)
    periods = sorted(df["_period"].unique())
    rows = []
    for start in range(0, len(periods) - train_periods - test_periods + 1):
        train_period_slice = periods[start:start + train_periods]
        test_period_slice = periods[start + train_periods:start + train_periods + test_periods]
        train_df = df[df["_period"].isin(train_period_slice)]
        test_df = df[df["_period"].isin(test_period_slice)]
        if train_df[target_col].nunique() < 2 or test_df[target_col].nunique() < 2:
            continue
        clf = CostSensitiveClassifier(cost_matrix=cost_matrix)
        clf.fit(train_df[feature_cols], train_df[target_col])
        opt = clf.optimize_threshold(train_df[feature_cols], train_df[target_col], **constraints)
        report = clf.loss_report(test_df[feature_cols], test_df[target_col])
        rows.append({
            "train_period_start": str(train_period_slice[0]),
            "train_period_end": str(train_period_slice[-1]),
            "test_period_start": str(test_period_slice[0]),
            "test_period_end": str(test_period_slice[-1]),
            "best_threshold": opt["best_threshold"],
            "test_total_cost": report["total_cost"],
            "test_precision": report["precision"],
            "test_recall": report["recall"],
            "test_flagged_rate": (report["false_positives"] + report["true_positives"]) / (report["true_negatives"] + report["false_positives"] + report["false_negatives"] + report["true_positives"]),
        })
    return pd.DataFrame(rows)
