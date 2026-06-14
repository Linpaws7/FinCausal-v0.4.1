import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.utils.validation import check_is_fitted
from .cost import CostMatrix
from .report import DecisionReport
from .validation import ensure_binary_target, ensure_no_missing, ensure_threshold, ensure_threshold_grid

class CostSensitiveClassifier(ClassifierMixin, BaseEstimator):
    """Finance-focused cost-sensitive classifier."""
    def __init__(self, base_model=None, cost_matrix=None, threshold=0.5, currency="GBP"):
        self.base_model = base_model
        self.cost_matrix = cost_matrix
        self.threshold = threshold
        self.currency = currency

    def _resolve_cost_matrix(self):
        if self.cost_matrix is None:
            return CostMatrix(false_positive=50, false_negative=500, currency=self.currency)
        if isinstance(self.cost_matrix, CostMatrix):
            return self.cost_matrix
        if isinstance(self.cost_matrix, dict):
            return CostMatrix.from_dict(self.cost_matrix, currency=self.currency)
        raise TypeError("cost_matrix must be None, dict, or CostMatrix.")

    def _get_model(self):
        if self.base_model is None or self.base_model == "logistic_regression":
            return LogisticRegression(max_iter=1000)
        if hasattr(self.base_model, "fit"):
            return self.base_model
        raise ValueError("base_model must be None, 'logistic_regression', or a sklearn-style estimator.")

    def fit(self, X, y):
        ensure_threshold(self.threshold)
        ensure_no_missing(X, y)
        ensure_binary_target(y)
        self.cost_matrix_ = self._resolve_cost_matrix()
        self.model_ = self._get_model()
        X_df = pd.DataFrame(X).copy()
        self.feature_names_in_ = np.asarray(X_df.columns.astype(str))
        self.n_features_in_ = X_df.shape[1]
        self.model_.fit(X_df, y)
        self.classes_ = np.array([0, 1])
        self.best_threshold_ = float(self.threshold)
        self.optimization_result_ = None
        return self

    def predict_proba(self, X):
        check_is_fitted(self, "model_")
        ensure_no_missing(X)
        X_df = pd.DataFrame(X).copy()
        if hasattr(self.model_, "predict_proba"):
            return self.model_.predict_proba(X_df)[:, 1]
        if hasattr(self.model_, "decision_function"):
            scores = self.model_.decision_function(X_df)
            return 1 / (1 + np.exp(-scores))
        raise ValueError("Underlying model must support predict_proba or decision_function.")

    def predict(self, X, threshold=None):
        check_is_fitted(self, "model_")
        threshold = self.best_threshold_ if threshold is None else threshold
        ensure_threshold(threshold)
        return (self.predict_proba(X) >= threshold).astype(int)

    def expected_loss(self, y_true, y_pred):
        check_is_fitted(self, "model_")
        ensure_binary_target(y_true)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        costs = self.cost_matrix_.as_confusion_costs()
        fp_cost = fp * costs.get("FP", 0); fn_cost = fn * costs.get("FN", 0)
        tp_cost = tp * costs.get("TP", 0); tn_cost = tn * costs.get("TN", 0)
        return {"true_negatives": int(tn), "false_positives": int(fp), "false_negatives": int(fn), "true_positives": int(tp),
                "false_positive_cost": float(fp_cost), "false_negative_cost": float(fn_cost),
                "true_positive_cost": float(tp_cost), "true_negative_cost": float(tn_cost),
                "total_cost": float(fp_cost + fn_cost + tp_cost + tn_cost)}

    def loss_report(self, X, y, threshold=None):
        check_is_fitted(self, "model_")
        ensure_no_missing(X, y); ensure_binary_target(y)
        threshold = self.best_threshold_ if threshold is None else threshold
        ensure_threshold(threshold)
        y_pred = self.predict(X, threshold=threshold)
        y_prob = self.predict_proba(X)
        loss = self.expected_loss(y, y_pred)
        try: auc = float(roc_auc_score(y, y_prob))
        except ValueError: auc = None
        metrics = {"threshold": float(threshold), "accuracy": float(accuracy_score(y, y_pred)),
                   "precision": float(precision_score(y, y_pred, zero_division=0)),
                   "recall": float(recall_score(y, y_pred, zero_division=0)),
                   "f1": float(f1_score(y, y_pred, zero_division=0)), "roc_auc": auc}
        return {**metrics, **loss}

    def optimize_threshold(
        self,
        X,
        y,
        thresholds=None,
        max_flagged_rate=None,
        min_precision=None,
        min_recall=None,
        max_false_positive_rate=None,
        max_false_negative_rate=None,
    ):
        """
        Optimize the decision threshold by minimizing expected financial loss.

        Optional business/model-governance constraints can be supplied to avoid
        unrealistic decision policies such as flagging nearly every customer.

        Parameters
        ----------
        X : array-like or pandas.DataFrame
            Feature matrix.
        y : array-like
            Binary target labels where 1 is the risky/default class.
        thresholds : array-like, optional
            Candidate threshold grid. If None, uses 0.01 to 0.99.
        max_flagged_rate : float, optional
            Maximum share of customers allowed to be flagged as risky.
        min_precision : float, optional
            Minimum required precision among flagged customers.
        min_recall : float, optional
            Minimum required recall for risky/default cases.
        max_false_positive_rate : float, optional
            Maximum false-positive rate among non-default customers.
        max_false_negative_rate : float, optional
            Maximum false-negative rate among default customers.

        Returns
        -------
        dict
            Includes the best threshold, minimum cost, full threshold table,
            feasible threshold table, applied constraints, and candidate counts.
        """
        check_is_fitted(self, "model_")
        ensure_no_missing(X, y)
        ensure_binary_target(y)

        thresholds = ensure_threshold_grid(
            np.linspace(0.01, 0.99, 99) if thresholds is None else thresholds
        )

        constraints = {
            "max_flagged_rate": max_flagged_rate,
            "min_precision": min_precision,
            "min_recall": min_recall,
            "max_false_positive_rate": max_false_positive_rate,
            "max_false_negative_rate": max_false_negative_rate,
        }

        for name, value in constraints.items():
            if value is not None:
                if not isinstance(value, (int, float)):
                    raise TypeError(f"{name} must be numeric when supplied.")
                if value < 0 or value > 1:
                    raise ValueError(f"{name} must be between 0 and 1.")

        results = [self.loss_report(X, y, threshold=t) for t in thresholds]
        results_df = pd.DataFrame(results)

        results_df["n_total"] = (
            results_df["true_negatives"]
            + results_df["false_positives"]
            + results_df["false_negatives"]
            + results_df["true_positives"]
        )
        results_df["flagged_count"] = (
            results_df["false_positives"] + results_df["true_positives"]
        )
        results_df["flagged_rate"] = results_df["flagged_count"] / results_df["n_total"]

        non_default_count = results_df["false_positives"] + results_df["true_negatives"]
        default_count = results_df["false_negatives"] + results_df["true_positives"]

        results_df["false_positive_rate"] = np.where(
            non_default_count > 0,
            results_df["false_positives"] / non_default_count,
            0.0,
        )
        results_df["false_negative_rate"] = np.where(
            default_count > 0,
            results_df["false_negatives"] / default_count,
            0.0,
        )

        feasible = results_df.copy()

        if max_flagged_rate is not None:
            feasible = feasible[feasible["flagged_rate"] <= max_flagged_rate]
        if min_precision is not None:
            feasible = feasible[feasible["precision"] >= min_precision]
        if min_recall is not None:
            feasible = feasible[feasible["recall"] >= min_recall]
        if max_false_positive_rate is not None:
            feasible = feasible[feasible["false_positive_rate"] <= max_false_positive_rate]
        if max_false_negative_rate is not None:
            feasible = feasible[feasible["false_negative_rate"] <= max_false_negative_rate]

        if feasible.empty:
            raise ValueError(
                "No threshold satisfies the supplied constraints. "
                "Relax the constraints, improve the model, or review the cost assumptions."
            )

        best_row = feasible.loc[feasible["total_cost"].idxmin()]
        self.best_threshold_ = float(best_row["threshold"])
        self.optimization_result_ = results_df
        self.feasible_thresholds_ = feasible
        self.threshold_constraints_ = constraints

        return {
            "best_threshold": self.best_threshold_,
            "minimum_cost": float(best_row["total_cost"]),
            "results": results_df,
            "feasible_results": feasible,
            "constraints": constraints,
            "n_thresholds": int(len(results_df)),
            "n_feasible_thresholds": int(len(feasible)),
        }

    def decision_report(self, X, y, baseline_threshold=0.5):
        check_is_fitted(self, "model_")
        ensure_threshold(baseline_threshold)
        if self.optimization_result_ is None:
            self.optimize_threshold(X, y)
        baseline = self.loss_report(X, y, threshold=baseline_threshold)
        optimized = self.loss_report(X, y, threshold=self.best_threshold_)
        baseline_cost = baseline["total_cost"]; optimized_cost = optimized["total_cost"]
        savings = baseline_cost - optimized_cost
        savings_pct = (savings / baseline_cost * 100) if baseline_cost else 0.0
        fp_cost = self.cost_matrix_.false_positive; fn_cost = self.cost_matrix_.false_negative
        constraints = getattr(self, "threshold_constraints_", {}) or {}
        active_constraints = {k: v for k, v in constraints.items() if v is not None}
        if active_constraints:
            constraint_text = ", ".join(f"{k}={v}" for k, v in active_constraints.items())
            rationale = (
                "The optimized threshold was selected by minimizing expected financial loss "
                f"subject to business/model-governance constraints ({constraint_text}). "
                "This avoids unrealistic policies such as flagging nearly the entire portfolio."
            )
        elif fn_cost > fp_cost:
            rationale = "The optimized threshold is lower because false negatives are more expensive than false positives. The model catches more risky cases, accepting more false alarms to reduce larger loss events."
        elif fp_cost > fn_cost:
            rationale = "The optimized threshold is higher because false positives are more expensive than false negatives. The model is more conservative before flagging risk."
        else:
            rationale = "False-positive and false-negative costs are equal, so the threshold mainly reflects model score distribution."
        limitations = "This report estimates loss using supplied cost assumptions and observed test labels. It does not prove causality, does not replace independent model validation, and should be reviewed for business, regulatory, and fairness requirements before production use."
        return DecisionReport(float(baseline_threshold), float(self.best_threshold_), float(baseline_cost), float(optimized_cost), float(savings), float(savings_pct), baseline, optimized, self.cost_matrix_.to_dict(), rationale, limitations)

    def summary(self, X, y, baseline_threshold=0.5):
        return self.decision_report(X, y, baseline_threshold).summary_text()

    def calibration_report(self, X, y, n_bins=10, strategy="quantile"):
        """Return calibration metrics for predicted probabilities."""
        check_is_fitted(self, "model_")
        from .calibration import calibration_summary
        return calibration_summary(y, self.predict_proba(X), n_bins=n_bins, strategy=strategy)

    def fairness_report(self, X, y, segment, threshold=None):
        """Return customer-impact metrics by segment for the decision policy."""
        check_is_fitted(self, "model_")
        from .fairness import segment_fairness_report
        preds = self.predict(X, threshold=threshold)
        return segment_fairness_report(y, preds, segment, cost_matrix=self.cost_matrix_)

    def score_drift_report(self, reference_X, current_X, bins=10):
        """Return PSI-based score drift between reference and current samples."""
        check_is_fitted(self, "model_")
        from .monitoring import score_drift_report
        return score_drift_report(self.predict_proba(reference_X), self.predict_proba(current_X), bins=bins)

    def feature_importance_report(self, X, y, scoring="roc_auc", n_repeats=5, random_state=42):
        """Return model-agnostic permutation importance for explanation notes."""
        check_is_fitted(self, "model_")
        from .explanation import permutation_importance_summary
        return permutation_importance_summary(self.model_, X, y, scoring=scoring, n_repeats=n_repeats, random_state=random_state)

    def stress_test(self, X, shock):
        check_is_fitted(self, "model_")
        ensure_no_missing(X)
        X_df = pd.DataFrame(X).copy(); X_stressed = X_df.copy()
        for feature, change in shock.items():
            if feature not in X_stressed.columns: raise ValueError(f"Feature '{feature}' not found in X.")
            if not isinstance(change, (int, float)): raise TypeError(f"Shock for '{feature}' must be numeric.")
            X_stressed[feature] = X_stressed[feature] * (1 + change)
        base_risk = float(np.mean(self.predict_proba(X_df))); stressed_risk = float(np.mean(self.predict_proba(X_stressed)))
        return {"base_average_risk": base_risk, "stressed_average_risk": stressed_risk, "risk_change": stressed_risk - base_risk, "shock": shock, "interpretation": "Positive risk_change means the scenario increases average predicted risk."}

    def simulate_intervention(self, X, changes):
        check_is_fitted(self, "model_")
        ensure_no_missing(X)
        X_df = pd.DataFrame(X).copy(); X_new = X_df.copy()
        for feature, change in changes.items():
            if feature not in X_new.columns: raise ValueError(f"Feature '{feature}' not found in X.")
            if not isinstance(change, (int, float)): raise TypeError(f"Intervention for '{feature}' must be numeric.")
            X_new[feature] = X_new[feature] * (1 + change)
        before = float(np.mean(self.predict_proba(X_df))); after = float(np.mean(self.predict_proba(X_new)))
        return {"average_risk_before": before, "average_risk_after": after, "estimated_risk_change": after - before, "changes": changes, "note": "Model-based simulation only. This is not proof of causality."}
