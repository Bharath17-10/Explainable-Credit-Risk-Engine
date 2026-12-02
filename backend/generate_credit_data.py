"""Generate a reproducible 5,000-record Indian consumer-credit dataset."""
import numpy as np
import pandas as pd

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
n = 5_000

ages = np.random.randint(21, 66, n)
genders = np.random.choice(["Female", "Male", "Non-binary"], n, p=[0.48, 0.50, 0.02])
employment_years = np.clip(np.round(np.random.gamma(2.2, 2.3, n) + (ages - 21) * 0.03, 1), 0, 35)
income = np.round(np.clip(np.random.lognormal(np.log(62000), 0.48, n), 18000, 350000), -2)
loan_amount = np.round(np.clip(income * np.random.uniform(0.7, 9.0, n), 50000, 1800000), -3)
tenure = np.random.choice([12, 24, 36, 48, 60], n, p=[0.10, 0.24, 0.38, 0.17, 0.11])
credit_score = np.round(np.clip(np.random.normal(690, 92, n), 300, 900)).astype(int)
existing_emi = np.round(np.clip(income * np.random.beta(1.5, 5.5, n) * 0.85, 0, 90000), -2)

r = 0.12 / 12
new_emi = loan_amount * r * (1 + r) ** tenure / ((1 + r) ** tenure - 1)
dti = (existing_emi + new_emi) / income
utilization = np.round(np.clip(np.random.beta(2.0, 3.0, n) * 100, 0, 100), 1)
late_payments = np.random.poisson(np.clip((750 - credit_score) / 85, 0.15, 4.5), n)
late_payments = np.minimum(late_payments, 12)
cashflow_volatility = np.round(np.clip(np.random.beta(2.2, 4.5, n), 0.05, 0.95), 2)
upi_transactions = np.random.poisson(np.clip(cashflow_volatility * 48 + utilization / 4, 8, 75), n)
utility_payment_consistency = np.round(np.clip(np.random.beta(8.5, 2.0, n), 0, 1), 3)

loan_to_income = loan_amount / income
emi_burden = (existing_emi + new_emi) / income
behavioral_risk_flag = (
    (late_payments >= 3)
    | (utilization >= 75)
    | (cashflow_volatility >= 0.60)
    | (utility_payment_consistency < 0.65)
).astype(int)
digital_risk_flag = ((upi_transactions > 55) & (cashflow_volatility > 0.55)).astype(int)

# Logistic-style latent risk is intentionally nonlinear to encourage model comparison.
log_odds = (
    -2.9
    + 2.25 * np.clip(dti - 0.40, -1, 1.5)
    + 0.031 * np.clip(utilization - 35, -35, 65)
    + 0.55 * late_payments
    + 0.012 * np.clip(700 - credit_score, -400, 400)
    + 1.55 * np.clip(cashflow_volatility - 0.30, -0.25, 0.65)
    - 0.085 * np.clip(employment_years, 0, 35)
    - 2.20 * (utility_payment_consistency - 0.70)
    + 0.55 * behavioral_risk_flag
    + np.random.normal(0, 0.45, n)
)
probability = 1 / (1 + np.exp(-log_odds))
default_status = np.where(np.random.random(n) < probability, 1, 0)

df = pd.DataFrame({
    "applicant_id": [f"IN_{i:05d}" for i in range(1, n + 1)],
    "age": ages,
    "gender": genders,
    "monthly_income_inr": income,
    "loan_amount_inr": loan_amount,
    "loan_tenure_months": tenure,
    "credit_score": credit_score,
    "existing_emi_inr": existing_emi,
    "dti_ratio": np.round(dti, 3),
    "loan_to_income_ratio": np.round(loan_to_income, 3),
    "emi_burden_ratio": np.round(emi_burden, 3),
    "credit_utilization_pct": utilization,
    "num_late_payments_12m": late_payments,
    "employment_years": employment_years,
    "cashflow_volatility_index": cashflow_volatility,
    "upi_transaction_velocity": upi_transactions,
    "utility_payment_consistency": utility_payment_consistency,
    "behavioral_risk_flag": behavioral_risk_flag,
    "digital_risk_flag": digital_risk_flag,
    "default_status": default_status,
})

df.to_csv("credit_risk_dataset.csv", index=False)
print(df.shape)
print(df["default_status"].value_counts().to_dict())
