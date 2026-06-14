import pandas as pd

import fincausal


def test_rolling_period_backtest_returns_expected_columns():
    X, y = fincausal.make_credit_risk_data(n_samples=240, random_state=42)
    data = X.copy()
    data["default_risk"] = y.values
    data["decision_date"] = pd.date_range("2024-01-01", periods=len(data), freq="D")

    result = fincausal.rolling_period_backtest(
        data,
        date_col="decision_date",
        target_col="default_risk",
        feature_cols=list(X.columns),
        train_periods=2,
        test_periods=1,
        period_freq="M",
        cost_matrix=fincausal.CostMatrix(false_positive=500, false_negative=5000),
    )

    assert not result.empty
    assert list(result.columns) == [
        "train_period_start",
        "train_period_end",
        "test_period_start",
        "test_period_end",
        "best_threshold",
        "test_total_cost",
        "test_precision",
        "test_recall",
        "test_flagged_rate",
    ]
    assert result["best_threshold"].between(0, 1).all()
    assert (result["test_total_cost"] >= 0).all()
