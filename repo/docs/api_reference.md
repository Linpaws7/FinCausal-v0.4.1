# API reference

FinCausal v0.4.1 exposes the following public workflow functions and classes.

## Data

- `make_credit_risk_data(n_samples=2000, random_state=42)`
- `load_credit_risk_csv(path, target_col="default_risk")`

## Costs and decisions

- `CostMatrix(false_positive, false_negative, true_positive=0.0, true_negative=0.0, currency="GBP")`
- `CostSensitiveClassifier(base_model=None, cost_matrix=None, threshold=0.5, currency="GBP")`
- `DecisionReport(...)`

## Backtesting

- `train_validation_test_split(X, y, test_size=0.2, validation_size=0.2, random_state=42, stratify=True)`
- `threshold_validation_backtest(X_train, y_train, X_val, y_val, X_test, y_test, cost_matrix=None, base_model=None, baseline_threshold=0.5, **constraints)`
- `rolling_period_backtest(data, date_col, target_col, feature_cols, train_periods=2, test_periods=1, period_freq="Q", cost_matrix=None, **constraints)`

## Calibration

- `calibration_table(y_true, y_score, n_bins=10, strategy="quantile")`
- `expected_calibration_error(y_true, y_score, n_bins=10, strategy="quantile")`
- `calibration_summary(y_true, y_score, n_bins=10, strategy="quantile")`

## Monitoring and customer impact

- `population_stability_index(reference, current, bins=10, eps=1e-6)`
- `feature_drift_report(reference_df, current_df, features=None, bins=10)`
- `score_drift_report(reference_scores, current_scores, bins=10)`
- `decision_monitoring_report(y_true, y_score, threshold)`
- `segment_fairness_report(y_true, y_pred, segment, cost_matrix=None)`
- `disparity_summary(report, rate_columns=None)`

## Explanation

- `permutation_importance_summary(model, X, y, scoring="roc_auc", n_repeats=5, random_state=42)`
- `decision_reason_codes(row, reference, features=None, top_n=5)`
