"""Quick FinCausal v0.4.1 workflow."""

import fincausal
from sklearn.ensemble import RandomForestClassifier


def main():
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

    print("FinCausal version:", fincausal.__version__)
    print("Optimized threshold:", report["optimization"]["best_threshold"])
    print("Baseline cost:", report["baseline_test_report"]["total_cost"])
    print("Optimized cost:", report["optimized_test_report"]["total_cost"])
    print("Cost savings:", report["test_cost_savings"])
    print("Savings percent:", round(report["test_savings_percent"], 2))


if __name__ == "__main__":
    main()
