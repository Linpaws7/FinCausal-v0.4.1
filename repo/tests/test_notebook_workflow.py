import numpy as np
from sklearn.ensemble import RandomForestClassifier

import fincausal


def _workflow():
    X, y = fincausal.make_credit_risk_data(n_samples=2000, random_state=42)
    X_train, X_val, X_test, y_train, y_val, y_test = fincausal.train_validation_test_split(
        X, y, test_size=0.2, validation_size=0.2, random_state=42, stratify=True
    )
    cost_matrix = fincausal.CostMatrix(false_positive=500, false_negative=5000, true_positive=0, true_negative=0, currency="GBP")
    base_model = RandomForestClassifier(n_estimators=300, random_state=42, class_weight="balanced", min_samples_leaf=20)
    report = fincausal.threshold_validation_backtest(
        X_train, y_train, X_val, y_val, X_test, y_test,
        cost_matrix=cost_matrix, base_model=base_model, baseline_threshold=0.5
    )
    return X_train, X_test, y_test, report, cost_matrix


def test_threshold_workflow_matches_v041_notebook_values():
    _, X_test, _, report, _ = _workflow()
    assert report["optimization"]["best_threshold"] == 0.22
    assert report["optimization"]["minimum_cost"] == 125500.0
    assert report["baseline_test_report"]["total_cost"] == 255500.0
    assert report["optimized_test_report"]["total_cost"] == 132000.0
    assert report["test_cost_savings"] == 123500.0
    assert round(report["test_savings_percent"], 2) == 48.34
    assert np.asarray(report["model"].predict_proba(X_test)).shape == (400,)


def test_calibration_monitoring_and_disparity_outputs():
    X_train, X_test, y_test, report, cost_matrix = _workflow()
    scores = np.asarray(report["model"].predict_proba(X_test))
    calibration = fincausal.calibration_summary(y_test, scores, n_bins=10, strategy="quantile")
    assert round(calibration["brier_score"], 3) == 0.177
    assert "table" in calibration
    assert list(calibration["table"].columns) == [
        "bin",
        "observations",
        "average_predicted_risk",
        "observed_event_rate",
        "calibration_gap",
        "absolute_calibration_gap",
    ]

    monitoring = fincausal.decision_monitoring_report(y_test, scores, threshold=0.22)
    assert monitoring["observations"] == 400
    assert round(monitoring["flagged_rate"], 3) == 0.785

    feature_drift = fincausal.feature_drift_report(X_train, X_test, features=list(X_train.columns), bins=10)
    assert set(feature_drift.columns) == {"feature", "psi", "drift_level"}

    y_pred = (scores >= 0.46).astype(int)
    segment = __import__("pandas").qcut(X_test["income"], q=3, labels=["Low income", "Middle income", "High income"])
    fair = fincausal.segment_fairness_report(y_test, y_pred, segment, cost_matrix=cost_matrix)
    disp = fincausal.disparity_summary(fair)
    assert "flagged_rate" in disp["metric"].tolist()
    assert "ratio_max_min" in disp.columns
