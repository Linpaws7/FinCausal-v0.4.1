import numpy as np
import pandas as pd

def ensure_binary_target(y):
    values = set(pd.Series(y).dropna().unique().tolist())
    if not values.issubset({0, 1, False, True}):
        raise ValueError("Target y must be binary with values 0/1 or False/True.")
    if len(values) < 2:
        raise ValueError("Target y must contain both classes: 0 and 1.")

def ensure_threshold(threshold):
    if not isinstance(threshold, (int, float)):
        raise TypeError("threshold must be numeric.")
    if threshold < 0 or threshold > 1:
        raise ValueError("threshold must be between 0 and 1.")

def ensure_threshold_grid(thresholds):
    arr = np.asarray(thresholds, dtype=float)
    if arr.ndim != 1 or len(arr) == 0:
        raise ValueError("thresholds must be a non-empty 1D list/array.")
    if np.any(arr < 0) or np.any(arr > 1):
        raise ValueError("all thresholds must be between 0 and 1.")
    return arr

def ensure_no_missing(X, y=None):
    X_df = pd.DataFrame(X)
    if X_df.empty:
        raise ValueError("X must not be empty.")
    if X_df.isna().any().any():
        missing = X_df.columns[X_df.isna().any()].tolist()
        raise ValueError(f"X contains missing values in columns: {missing}")
    non_numeric = X_df.select_dtypes(exclude="number").columns.tolist()
    if non_numeric:
        raise ValueError(f"All features must be numeric for this MVP. Non-numeric columns: {non_numeric}")
    if y is not None:
        y_series = pd.Series(y)
        if len(X_df) != len(y_series):
            raise ValueError("X and y must have the same number of rows.")
        if y_series.isna().any():
            raise ValueError("Target y contains missing values.")
