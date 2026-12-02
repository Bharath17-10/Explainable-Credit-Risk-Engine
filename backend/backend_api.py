"""FastAPI service for explainable, real-time Indian consumer-credit decisions."""
from __future__ import annotations

from pathlib import Path
from typing import List
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
import shap
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model_pipeline.joblib"
if not MODEL_PATH.exists():
    raise RuntimeError("model_pipeline.joblib is missing. Run train_credit_model.py first.")

artifact = joblib.load(MODEL_PATH)
pipeline = artifact["pipeline"]
features = artifact["features"]
threshold = float(artifact["threshold"])
MINIMUM_CREDIT_SCORE = 600

app = FastAPI(
    title="Explainable Indian Credit Risk API",
    version=artifact["model_version"],
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class LoanApplication(BaseModel):
    age: int = Field(ge=21, le=65)
    gender: str = Field(default="Prefer not to say")
    monthly_income_inr: float = Field(gt=0)
    loan_amount_inr: float = Field(gt=0)
    loan_tenure_months: int = Field(gt=0)
    credit_score: int = Field(ge=300, le=900)
    existing_emi_inr: float = Field(ge=0)
    credit_utilization_pct: float = Field(ge=0, le=100)
    num_late_payments_12m: int = Field(ge=0, le=12)
    employment_years: float = Field(ge=0, le=50)
    cashflow_volatility_index: float = Field(ge=0.05, le=0.95)
    upi_transaction_velocity: int = Field(ge=0)
    utility_payment_consistency: float = Field(ge=0, le=1)


class BatchRequest(BaseModel):
    applications: List[LoanApplication]


class LoanApplicationDetails(BaseModel):
    full_name: str = Field(min_length=2, max_length=100)
    email: str = Field(pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$", max_length=254)
    mobile: str = Field(pattern=r"^(?:\+91[- ]?)?[6-9][0-9]{9}$", max_length=14)
    employment_type: str = Field(min_length=2, max_length=40)
    loan_purpose: str = Field(min_length=2, max_length=60)
    loan_amount_inr: float = Field(gt=0)
    loan_tenure_months: int = Field(gt=0)
    consent_demo_only: bool
    risk_profile: LoanApplication


def engineered_row(data: LoanApplication) -> pd.DataFrame:
    r = 0.12 / 12
    n = data.loan_tenure_months
    new_emi = data.loan_amount_inr * r * (1 + r) ** n / ((1 + r) ** n - 1)
    dti = (data.existing_emi_inr + new_emi) / max(data.monthly_income_inr, 1)
    loan_to_income = data.loan_amount_inr / max(data.monthly_income_inr, 1)
    emi_burden = (data.existing_emi_inr + new_emi) / max(data.monthly_income_inr, 1)
    behavioral_flag = int(
        data.num_late_payments_12m >= 3
        or data.credit_utilization_pct >= 75
        or data.cashflow_volatility_index >= 0.60
        or data.utility_payment_consistency < 0.65
    )
    digital_flag = int(
        data.upi_transaction_velocity > 55
        and data.cashflow_volatility_index > 0.55
    )
    row = {
        "age": data.age,
        "gender": data.gender,
        "monthly_income_inr": data.monthly_income_inr,
        "loan_amount_inr": data.loan_amount_inr,
        "loan_tenure_months": data.loan_tenure_months,
        "credit_score": data.credit_score,
        "existing_emi_inr": data.existing_emi_inr,
        "dti_ratio": dti,
        "loan_to_income_ratio": loan_to_income,
        "emi_burden_ratio": emi_burden,
        "credit_utilization_pct": data.credit_utilization_pct,
        "num_late_payments_12m": data.num_late_payments_12m,
        "employment_years": data.employment_years,
        "cashflow_volatility_index": data.cashflow_volatility_index,
        "upi_transaction_velocity": data.upi_transaction_velocity,
        "utility_payment_consistency": data.utility_payment_consistency,
        "behavioral_risk_flag": behavioral_flag,
        "digital_risk_flag": digital_flag,
    }
    return pd.DataFrame([row], columns=features)


def get_shap_impacts(row: pd.DataFrame) -> dict:
    preprocessor = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]
    transformed = preprocessor.transform(row)
    explainer = shap.TreeExplainer(model)
    values = explainer.shap_values(transformed)
    if isinstance(values, list):
        values = values[1]
    values = np.asarray(values)
    if values.ndim == 3:
        values = values[:, :, 1]
    vector = values[0]
    names = list(preprocessor.get_feature_names_out())
    clean_names = [name.split("__", 1)[-1] for name in names]
    combined = {}
    for name, value in zip(clean_names, vector):
        combined[name] = combined.get(name, 0.0) + float(value)
    return dict(sorted(combined.items(), key=lambda item: abs(item[1]), reverse=True)[:8])


def counterfactuals(data: LoanApplication, probability: float) -> dict:
    recommendations = []
    if decision(probability, data.credit_score) != "APPROVED":
        monthly_rate = 0.12 / 12
        months = data.loan_tenure_months
        estimated_emi = data.loan_amount_inr * monthly_rate * (1 + monthly_rate) ** months / (
            (1 + monthly_rate) ** months - 1
        )
        monthly_debt_ratio = (data.existing_emi_inr + estimated_emi) / max(
            data.monthly_income_inr, 1
        )
        if monthly_debt_ratio >= 0.40:
            recommendations.append(
                f"Estimated existing and new EMIs use about {monthly_debt_ratio:.0%} of monthly income. "
                "Consider paying down existing debt, requesting a smaller amount, or comparing a longer "
                "tenure while checking the total interest cost. Lenders set their own affordability limits."
            )
        if data.credit_score < MINIMUM_CREDIT_SCORE:
            recommendations.append(
                f"Your credit score ({data.credit_score}) is below this demo's minimum of "
                f"{MINIMUM_CREDIT_SCORE}. Review your CIBIL report for errors, keep repayments on time, "
                "and check again after updated records appear."
            )
        if data.credit_utilization_pct >= 30:
            recommendations.append(
                f"Gradually lower revolving-credit utilization (currently {data.credit_utilization_pct:.1f}%); "
                "aiming below 30% may help if affordable, but do not take on extra debt to reach a target."
            )
        if data.num_late_payments_12m > 0:
            recommendations.append(
                "Bring overdue accounts current and build a consistent on-time repayment history. "
                "It can take time for updated payments to appear on your credit report."
            )
        if MINIMUM_CREDIT_SCORE <= data.credit_score < 700:
            recommendations.append(
                "Review your CIBIL/credit reports for errors and dispute inaccuracies with the bureau; "
                "keep all repayments on time and avoid frequent new credit applications."
            )
        if data.employment_years < 2:
            recommendations.append(
                "Build a stable, documented income history; keep payslips and bank statements, "
                "or tax returns if self-employed."
            )
        if data.cashflow_volatility_index >= 0.55:
            recommendations.append(
                "Track monthly cash flow, avoid bounced payments or overdrafts, and build a buffer "
                "for regular expenses where possible."
            )
        if data.utility_payment_consistency < 0.80:
            recommendations.append(
                "Pay utility bills by their due dates and keep payment records to build a consistent history."
            )
        if not recommendations:
            recommendations.append(
                "Review your credit report and current debts, and ask a lender which criteria affected "
                "its decision before applying again."
            )
    else:
        recommendations.append("No improvement action is suggested by this estimate.")
    return {
        "threshold": threshold,
        "recommendations": recommendations,
    }


def policy_reasons(data: LoanApplication) -> list[str]:
    if data.credit_score < MINIMUM_CREDIT_SCORE:
        return [
            f"Credit score {data.credit_score} is below this demo's minimum of "
            f"{MINIMUM_CREDIT_SCORE}; the application is declined by the score policy."
        ]
    return []


def decision(probability: float, credit_score: int | None = None) -> str:
    if credit_score is not None and credit_score < MINIMUM_CREDIT_SCORE:
        return "DECLINED"
    if probability < 0.30:
        return "APPROVED"
    if probability < 0.55:
        return "MANUAL REVIEW"
    return "DECLINED"


def build_loan_offer(data: LoanApplication) -> dict:
    annual_rate_pct = 12.0
    monthly_rate = annual_rate_pct / 100 / 12
    months = data.loan_tenure_months
    emi = data.loan_amount_inr * monthly_rate * (1 + monthly_rate) ** months / (
        (1 + monthly_rate) ** months - 1
    )
    total_repayment = emi * months
    return {
        "loan_amount_inr": round(data.loan_amount_inr, 2),
        "tenure_months": months,
        "annual_interest_rate_assumption_pct": annual_rate_pct,
        "estimated_monthly_emi_inr": round(emi, 2),
        "estimated_total_repayment_inr": round(total_repayment, 2),
        "estimated_total_interest_inr": round(total_repayment - data.loan_amount_inr, 2),
        "is_illustrative": True,
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": True,
        "model_version": artifact["model_version"],
        "threshold": threshold,
        "minimum_credit_score": MINIMUM_CREDIT_SCORE,
    }


@app.post("/predict")
def predict(data: LoanApplication):
    try:
        row = engineered_row(data)
        probability = float(pipeline.predict_proba(row)[:, 1][0])
        impacts = get_shap_impacts(row)
        r = 0.12 / 12
        n = data.loan_tenure_months
        emi = data.loan_amount_inr * r * (1 + r) ** n / ((1 + r) ** n - 1)
        dti = (data.existing_emi_inr + emi) / max(data.monthly_income_inr, 1)
        prediction = {
            "probability_of_default_pct": round(probability * 100, 2),
            "dti_ratio": round(dti, 3),
            "loan_to_income_ratio": round(data.loan_amount_inr / max(data.monthly_income_inr, 1), 3),
            "emi_burden_ratio": round((data.existing_emi_inr + emi) / max(data.monthly_income_inr, 1), 3),
            "decision": decision(probability, data.credit_score),
            "policy_reasons": policy_reasons(data),
            "impacts": {key: round(value * 100, 2) for key, value in impacts.items()},
            "counterfactuals": counterfactuals(data, probability),
            "model_version": artifact["model_version"],
        }
        if prediction["decision"] == "APPROVED":
            prediction["loan_offer"] = build_loan_offer(data)
        return prediction
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference failed: {exc}") from exc


@app.post("/applications/demo")
def submit_demo_application(data: LoanApplicationDetails):
    if not data.consent_demo_only:
        raise HTTPException(status_code=422, detail="Demo-only consent is required.")
    risk_probability = float(
        pipeline.predict_proba(engineered_row(data.risk_profile))[:, 1][0]
    )
    risk_decision = decision(risk_probability, data.risk_profile.credit_score)
    if risk_decision != "APPROVED":
        if data.risk_profile.credit_score < MINIMUM_CREDIT_SCORE:
            detail = (
                f"Credit score {data.risk_profile.credit_score} is below this demo's minimum of "
                f"{MINIMUM_CREDIT_SCORE}; the application is declined."
            )
        else:
            detail = "The current risk assessment is not approved for the demo application flow."
        raise HTTPException(
            status_code=409,
            detail=detail,
        )
    if (
        data.loan_amount_inr != data.risk_profile.loan_amount_inr
        or data.loan_tenure_months != data.risk_profile.loan_tenure_months
    ):
        raise HTTPException(
            status_code=422,
            detail="Application amount and tenure must match the evaluated risk profile.",
        )
    return {
        "reference": f"DEMO-{uuid4().hex[:8].upper()}",
        "status": "demo_only_not_stored",
        "message": "Demo application details validated. No lender was contacted and no personal details were stored.",
        "probability_of_default_pct": round(risk_probability * 100, 2),
        "decision": risk_decision,
        "loan_offer": build_loan_offer(data.risk_profile),
    }


@app.post("/predict/batch")
def predict_batch(request: BatchRequest):
    if not request.applications:
        raise HTTPException(status_code=422, detail="At least one application is required.")
    if len(request.applications) > 500:
        raise HTTPException(status_code=422, detail="Maximum batch size is 500 applications.")
    rows = pd.concat([engineered_row(item) for item in request.applications], ignore_index=True)
    probabilities = pipeline.predict_proba(rows)[:, 1]
    results = []
    for data, probability in zip(request.applications, probabilities):
        results.append({
            "probability_of_default_pct": round(float(probability) * 100, 2),
            "decision": decision(float(probability), data.credit_score),
            "policy_reasons": policy_reasons(data),
        })
    return {"count": len(results), "results": results}
