"""Generate the FinCausal v0.4.1 credit-risk model-risk workbook.

This script follows the v0.4.1 notebook workflow and writes a multi-sheet Excel
risk pack for model-risk / analyst review.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import fincausal
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def _positive_scores(model, X):
    proba = np.asarray(model.predict_proba(X))
    if proba.ndim == 2:
        return proba[:, 1]
    return proba


def _evaluate_policy(y_true, scores, threshold, cost_matrix):
    y_true_array = np.asarray(y_true)
    y_pred = (scores >= threshold).astype(int)

    tp = int(((y_pred == 1) & (y_true_array == 1)).sum())
    tn = int(((y_pred == 0) & (y_true_array == 0)).sum())
    fp = int(((y_pred == 1) & (y_true_array == 0)).sum())
    fn = int(((y_pred == 0) & (y_true_array == 1)).sum())

    total_cost = (
        fp * cost_matrix.false_positive
        + fn * cost_matrix.false_negative
        + tp * cost_matrix.true_positive
        + tn * cost_matrix.true_negative
    )

    return {
        "Average Score": scores.mean(),
        "Flagged Rate": y_pred.mean(),
        "True Positives": tp,
        "False Positives": fp,
        "False Negatives": fn,
        "True Negatives": tn,
        "Total Cost": total_cost,
    }


def build_model_risk_pack(output_file="fincausal_credit_risk_model_risk_pack.xlsx"):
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

    constrained_report = fincausal.threshold_validation_backtest(
        X_train,
        y_train,
        X_val,
        y_val,
        X_test,
        y_test,
        cost_matrix=cost_matrix,
        base_model=base_model,
        baseline_threshold=0.50,
        max_flagged_rate=0.40,
    )

    baseline = report["baseline_test_report"]
    optimized = report["optimized_test_report"]
    constrained = constrained_report["optimized_test_report"]

    comparison = pd.DataFrame({
        "Metric": [
            "Threshold", "Accuracy", "Precision", "Recall", "False Positives",
            "False Negatives", "True Positives", "True Negatives", "Total Cost",
            "Cost Savings", "Savings Percent",
        ],
        "Baseline 0.50": [
            baseline["threshold"], baseline["accuracy"], baseline["precision"], baseline["recall"],
            baseline["false_positives"], baseline["false_negatives"], baseline["true_positives"],
            baseline["true_negatives"], baseline["total_cost"], 0, 0,
        ],
        "Unconstrained Optimized": [
            optimized["threshold"], optimized["accuracy"], optimized["precision"], optimized["recall"],
            optimized["false_positives"], optimized["false_negatives"], optimized["true_positives"],
            optimized["true_negatives"], optimized["total_cost"], report["test_cost_savings"],
            report["test_savings_percent"],
        ],
        "Constrained max 40% flagged": [
            constrained["threshold"], constrained["accuracy"], constrained["precision"], constrained["recall"],
            constrained["false_positives"], constrained["false_negatives"], constrained["true_positives"],
            constrained["true_negatives"], constrained["total_cost"], constrained_report["test_cost_savings"],
            constrained_report["test_savings_percent"],
        ],
    })

    workload_summary = pd.DataFrame({
        "Strategy": ["Baseline 0.50", "Unconstrained optimized", "Constrained max 40% flagged"],
        "Threshold": [baseline["threshold"], optimized["threshold"], constrained["threshold"]],
        "Flagged Rate": [
            (baseline["false_positives"] + baseline["true_positives"]) / len(y_test),
            (optimized["false_positives"] + optimized["true_positives"]) / len(y_test),
            (constrained["false_positives"] + constrained["true_positives"]) / len(y_test),
        ],
        "Total Cost": [baseline["total_cost"], optimized["total_cost"], constrained["total_cost"]],
        "Cost Savings": [0, report["test_cost_savings"], constrained_report["test_cost_savings"]],
    })

    y_score_test = _positive_scores(report["model"], X_test)
    calibration = fincausal.calibration_summary(y_test, y_score_test, n_bins=10, strategy="quantile")
    importance = fincausal.permutation_importance_summary(
        model=report["model"],
        X=X_test,
        y=y_test,
        scoring="roc_auc",
        n_repeats=5,
        random_state=42,
    )
    feature_drift = fincausal.feature_drift_report(
        reference_df=X_train,
        current_df=X_test,
        features=list(X_train.columns),
        bins=10,
    )
    score_drift = fincausal.score_drift_report(
        reference_scores=_positive_scores(report["model"], X_train),
        current_scores=y_score_test,
        bins=10,
    )

    constrained_threshold = constrained_report["optimization"]["best_threshold"]
    y_pred_constrained = (y_score_test >= constrained_threshold).astype(int)
    income_segment = pd.qcut(X_test["income"], q=3, labels=["Low income", "Middle income", "High income"])
    fairness_report = fincausal.segment_fairness_report(
        y_true=y_test,
        y_pred=y_pred_constrained,
        segment=income_segment,
        cost_matrix=cost_matrix,
    )
    disparity = fincausal.disparity_summary(fairness_report)

    challenger_models = {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
        ]),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            random_state=42,
            class_weight="balanced",
            min_samples_leaf=20,
            n_jobs=1,
        ),
    }

    challenger_results = []
    for model_name, candidate_model in challenger_models.items():
        result = fincausal.threshold_validation_backtest(
            X_train,
            y_train,
            X_val,
            y_val,
            X_test,
            y_test,
            cost_matrix=cost_matrix,
            base_model=candidate_model,
            baseline_threshold=0.50,
            max_flagged_rate=0.40,
        )
        base = result["baseline_test_report"]
        opt = result["optimized_test_report"]
        flagged_rate = (opt["false_positives"] + opt["true_positives"]) / len(y_test)
        challenger_results.append({
            "Model": model_name,
            "Optimized Threshold": opt["threshold"],
            "ROC AUC": opt["roc_auc"],
            "Accuracy": opt["accuracy"],
            "Precision": opt["precision"],
            "Recall": opt["recall"],
            "False Positives": opt["false_positives"],
            "False Negatives": opt["false_negatives"],
            "Flagged Rate": flagged_rate,
            "Baseline Cost": base["total_cost"],
            "Optimized Cost": opt["total_cost"],
            "Cost Savings": result["test_cost_savings"],
            "Savings Percent": result["test_savings_percent"],
        })
    challenger_table = pd.DataFrame(challenger_results)

    calibration_results = []
    for model_name, candidate_model in challenger_models.items():
        candidate_model.fit(X_train, y_train)
        scores = _positive_scores(candidate_model, X_test)
        cal = fincausal.calibration_summary(y_test, scores, n_bins=10, strategy="quantile")
        calibration_results.append({
            "Model": model_name,
            "Brier Score": cal["brier_score"],
            "Expected Calibration Error": cal["expected_calibration_error"],
        })
    calibration_comparison = pd.DataFrame(calibration_results)

    stress_scenarios = {"Base case": X_test.copy()}
    scenario = X_test.copy(); scenario["income"] = scenario["income"] * 0.90
    stress_scenarios["Income down 10%"] = scenario
    scenario = X_test.copy(); scenario["debt_to_income"] = scenario["debt_to_income"] * 1.20
    stress_scenarios["Debt-to-income up 20%"] = scenario
    scenario = X_test.copy(); scenario["missed_payments"] = scenario["missed_payments"] + 1
    stress_scenarios["Missed payments +1"] = scenario
    scenario = X_test.copy()
    scenario["income"] = scenario["income"] * 0.90
    scenario["debt_to_income"] = scenario["debt_to_income"] * 1.20
    scenario["missed_payments"] = scenario["missed_payments"] + 1
    scenario["transaction_risk"] = scenario["transaction_risk"] * 1.15
    stress_scenarios["Combined downturn"] = scenario

    stress_results = []
    for _, row in challenger_table.iterrows():
        model_name = row["Model"]
        threshold = row["Optimized Threshold"]
        fitted_model = challenger_models[model_name]
        for scenario_name, X_scenario in stress_scenarios.items():
            scores = _positive_scores(fitted_model, X_scenario)
            metrics = _evaluate_policy(y_test, scores, threshold, cost_matrix)
            stress_results.append({"Model": model_name, "Scenario": scenario_name, "Threshold": threshold, **metrics})
    stress_test_table = pd.DataFrame(stress_results)

    model_risk_summary = challenger_table.merge(calibration_comparison, on="Model", how="left")
    model_risk_summary["Interpretability"] = model_risk_summary["Model"].map({
        "Logistic Regression": "High",
        "Random Forest": "Medium",
    })
    model_risk_summary["Governance View"] = np.where(
        model_risk_summary["Model"] == "Logistic Regression",
        "Preferred challenger for explainability and discrimination",
        "Higher cost-saving candidate but less transparent",
    )

    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(output_file, engine="openpyxl") as writer:
        model_risk_summary.to_excel(writer, sheet_name="Model Risk Summary", index=False)
        challenger_table.to_excel(writer, sheet_name="Champion Challenger", index=False)
        calibration_comparison.to_excel(writer, sheet_name="Calibration", index=False)
        stress_test_table.to_excel(writer, sheet_name="Stress Testing", index=False)
        comparison.to_excel(writer, sheet_name="Threshold Strategies", index=False)
        workload_summary.to_excel(writer, sheet_name="Review Workload", index=False)
        importance.to_excel(writer, sheet_name="Feature Importance", index=False)
        calibration["table"].to_excel(writer, sheet_name="Calibration Table", index=False)
        feature_drift.to_excel(writer, sheet_name="Feature Drift", index=False)
        pd.DataFrame([score_drift]).to_excel(writer, sheet_name="Score Drift", index=False)
        fairness_report.to_excel(writer, sheet_name="Segment Monitoring", index=False)
        disparity.to_excel(writer, sheet_name="Disparity Summary", index=False)

    return output_file


if __name__ == "__main__":
    path = build_model_risk_pack()
    print(f"Saved final model-risk pack: {path}")
