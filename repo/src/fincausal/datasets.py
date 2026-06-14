import numpy as np
import pandas as pd

def make_credit_risk_data(n_samples=2000, random_state=42):
    """Generate realistic synthetic credit-risk data for demos and tests."""
    rng = np.random.default_rng(random_state)
    income = rng.normal(45000, 15000, n_samples).clip(12000, 120000)
    loan_amount = rng.normal(15000, 7000, n_samples).clip(1000, 60000)
    debt_to_income = (loan_amount / income + rng.normal(0.25, 0.12, n_samples)).clip(0.02, 1.5)
    account_age = rng.normal(5, 3, n_samples).clip(0.1, 25)
    missed_payments = rng.poisson(0.6, n_samples).clip(0, 8)
    transaction_risk = rng.beta(2, 5, n_samples)
    logit = (-3.0 - 0.000025 * income + 0.000045 * loan_amount + 2.8 * debt_to_income
             - 0.12 * account_age + 0.65 * missed_payments + 2.2 * transaction_risk)
    probability = 1 / (1 + np.exp(-logit))
    target = rng.binomial(1, probability)
    X = pd.DataFrame({"income": income, "loan_amount": loan_amount, "debt_to_income": debt_to_income,
                      "account_age": account_age, "missed_payments": missed_payments, "transaction_risk": transaction_risk})
    y = pd.Series(target, name="default_risk")
    return X, y
