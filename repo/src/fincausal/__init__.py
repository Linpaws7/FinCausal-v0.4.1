"""FinCausal: finance-focused decision intelligence tools."""
from .cost import CostMatrix
from .decision import CostSensitiveClassifier
from .datasets import make_credit_risk_data
from .report import DecisionReport
from .calibration import calibration_table, calibration_summary, expected_calibration_error
from .fairness import segment_fairness_report, disparity_summary
from .monitoring import population_stability_index, feature_drift_report, score_drift_report, decision_monitoring_report
from .explanation import permutation_importance_summary, decision_reason_codes
from .backtesting import train_validation_test_split, threshold_validation_backtest, rolling_period_backtest
from .benchmarks import load_credit_risk_csv, benchmark_metadata

__version__ = "0.4.1"

__all__ = [
    "CostMatrix",
    "CostSensitiveClassifier",
    "DecisionReport",
    "make_credit_risk_data",
    "calibration_table",
    "calibration_summary",
    "expected_calibration_error",
    "segment_fairness_report",
    "disparity_summary",
    "population_stability_index",
    "feature_drift_report",
    "score_drift_report",
    "decision_monitoring_report",
    "permutation_importance_summary",
    "decision_reason_codes",
    "train_validation_test_split",
    "threshold_validation_backtest",
    "rolling_period_backtest",
    "load_credit_risk_csv",
    "benchmark_metadata",
]
