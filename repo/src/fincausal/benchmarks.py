"""Benchmark-data helpers for examples and reproducible demos."""

from __future__ import annotations

import pandas as pd


def load_credit_risk_csv(path, target_col="default_risk"):
    """Load a user-supplied credit-risk CSV and split into X/y.

    This helper lets users run FinCausal on public benchmark CSVs or internal
    sandbox datasets without changing the core API.
    """
    df = pd.read_csv(path)
    if target_col not in df.columns:
        raise ValueError(f"target_col '{target_col}' not found in CSV.")
    X = df.drop(columns=[target_col])
    y = df[target_col]
    return X, y


def benchmark_metadata():
    """Return recommended benchmark workflow notes."""
    return {
        "synthetic_credit_risk": "Built-in make_credit_risk_data for demos and tests.",
        "external_csv": "Use load_credit_risk_csv(path, target_col) for public benchmark or internal sandbox data.",
        "minimum_expected_workflow": [
            "train/validation/test split",
            "baseline threshold evaluation",
            "constrained threshold optimisation",
            "calibration report",
            "segment/customer-impact report",
            "stress/drift checks",
        ],
    }
