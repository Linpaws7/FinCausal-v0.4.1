# FinCausal

[![PyPI version](https://img.shields.io/pypi/v/fincausal.svg)](https://pypi.org/project/fincausal/)
[![Tests](https://github.com/Linpaws7/Fincausal/actions/workflows/tests.yml/badge.svg)](https://github.com/Linpaws7/Fincausal/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**FinCausal** is a finance-focused Python library for decision-risk analysis, cost-sensitive classification, and model-governance workflows in credit-risk, fraud-detection, AML-alerting, and operational review settings.

The library is built around a practical analyst problem: a model score is not a decision by itself. Analysts still need to choose an operating threshold, quantify false-positive and false-negative costs, understand review workload, test calibration, monitor drift, check customer-impact segments, and document the evidence behind a decision policy.

Current public release:

```bash
pip install fincausal==0.4.1
```

## Version 0.4.1

Version `0.4.1` adds the governance modules used in the credit-risk model-risk notebook:

- constrained cost-sensitive threshold optimisation
- validation/test decision backtesting
- baseline versus optimised threshold comparison
- false-positive and false-negative cost analysis
- calibration table, Brier score, and expected calibration error
- model monitoring and population-stability-index drift checks
- segment-level customer-impact monitoring
- disparity summaries across operating metrics
- permutation-importance explanation utilities
- reason-code style deviation diagnostics
- rolling-period backtesting helper
- external credit-risk CSV loader

## Quick start

```python
import fincausal
from sklearn.ensemble import RandomForestClassifier

X, y = fincausal.make_credit_risk_data(n_samples=2000, random_state=42)

X_train, X_val, X_test, y_train, y_val, y_test = fincausal.train_validation_test_split(
    X,
    y,
    test_size=0.20,
    validation_size=0.20,
    random_state=42,
    stratify=True,
)

cost_matrix = fincausal.CostMatrix(
    false_positive=500,
    false_negative=5000,
    true_positive=0,
    true_negative=0,
    currency="GBP",
)

base_model = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    class_weight="balanced",
    min_samples_leaf=20,
)

report = fincausal.threshold_validation_backtest(
    X_train,
    y_train,
    X_val,
    y_val,
    X_test,
    y_test,
    cost_matrix=cost_matrix,
    base_model=base_model,
    baseline_threshold=0.50,
)

print(report["optimization"]["best_threshold"])
print(report["baseline_test_report"]["total_cost"])
print(report["optimized_test_report"]["total_cost"])
print(report["test_cost_savings"])
```

## Notebook workflow output

The repository includes a notebook-aligned example that reproduces the v0.4.1 credit-risk workflow:

```bash
python examples/generate_model_risk_pack.py
```

The script creates:

```text
fincausal_credit_risk_model_risk_pack.xlsx
```

The workbook contains the same reporting sections used in the notebook:

- Model Risk Summary
- Champion Challenger
- Calibration
- Stress Testing
- Threshold Strategies
- Review Workload
- Feature Importance
- Calibration Table
- Feature Drift
- Score Drift
- Segment Monitoring
- Disparity Summary

## Public API

```python
from fincausal import (
    CostMatrix,
    CostSensitiveClassifier,
    DecisionReport,
    make_credit_risk_data,
    train_validation_test_split,
    threshold_validation_backtest,
    rolling_period_backtest,
    calibration_summary,
    calibration_table,
    expected_calibration_error,
    permutation_importance_summary,
    decision_reason_codes,
    decision_monitoring_report,
    feature_drift_report,
    score_drift_report,
    population_stability_index,
    segment_fairness_report,
    disparity_summary,
    load_credit_risk_csv,
    benchmark_metadata,
)
```

## Development

```bash
git clone https://github.com/Linpaws7/Fincausal.git
cd Fincausal
python -m pip install -e ".[dev,examples]"
pytest
```

## Repository structure

```text
.
├── .github/workflows/tests.yml
├── docs/
├── examples/
│   ├── generate_model_risk_pack.py
│   └── quickstart.py
├── notebooks/
│   └── credit_risk_model_risk_pack_demo.ipynb
├── src/fincausal/
│   ├── __init__.py
│   ├── backtesting.py
│   ├── benchmarks.py
│   ├── calibration.py
│   ├── cost.py
│   ├── datasets.py
│   ├── decision.py
│   ├── explanation.py
│   ├── fairness.py
│   ├── monitoring.py
│   ├── report.py
│   └── validation.py
├── tests/
├── pyproject.toml
├── README.md
├── LICENSE
└── CITATION.cff
```

## Status and limits

FinCausal is an early-stage open-source finance analytics library. It is suitable for demonstrations, research-style workflows, model-governance experiments, credit-risk analytics examples, and model-validation examples.

It is not a production bank decision engine. It does not include real customer data, live bureau integrations, deployment infrastructure, access controls, audit infrastructure, security review, or regulatory sign-off. Production use would require independent validation, security review, governance approval, and testing on institution-specific data.

## License

MIT License.
