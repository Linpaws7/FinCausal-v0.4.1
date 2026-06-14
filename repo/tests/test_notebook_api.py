import inspect

import fincausal


def test_public_version_and_signatures():
    assert fincausal.__version__ == "0.4.1"
    assert str(inspect.signature(fincausal.make_credit_risk_data)) == "(n_samples=2000, random_state=42)"
    assert str(inspect.signature(fincausal.CostMatrix)) == "(false_positive: float, false_negative: float, true_positive: float = 0.0, true_negative: float = 0.0, currency: str = 'GBP') -> None"
    assert str(inspect.signature(fincausal.CostSensitiveClassifier)) == "(base_model=None, cost_matrix=None, threshold=0.5, currency='GBP')"
    assert str(inspect.signature(fincausal.train_validation_test_split)) == "(X, y, test_size=0.2, validation_size=0.2, random_state=42, stratify=True)"
    assert str(inspect.signature(fincausal.calibration_summary)) == "(y_true, y_score, n_bins=10, strategy='quantile')"


def test_dataset_matches_v041_notebook_shape_and_default_rate():
    X, y = fincausal.make_credit_risk_data(n_samples=2000, random_state=42)
    assert X.shape == (2000, 6)
    assert list(X.columns) == [
        "income",
        "loan_amount",
        "debt_to_income",
        "account_age",
        "missed_payments",
        "transaction_risk",
    ]
    assert y.name == "default_risk"
    assert int(y.sum()) == 582
    assert round(float(y.mean()), 3) == 0.291
