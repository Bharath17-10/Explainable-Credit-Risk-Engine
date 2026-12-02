# Explainable Real-Time Indian Loan Default & Credit Risk System

## Project Summary
An end-to-end CA4 Machine Learning project for estimating consumer-loan default risk in INR. The system includes a reproducible 5,000-row Indian financial-context dataset, feature engineering, model comparison, stratified cross-validation, tuning, ensembles, SHAP explainability, fairness auditing, a complete joblib pipeline, FastAPI backend, and interactive frontend.

## Dataset
`credit_risk_dataset.csv` is synthetic and intended for academic demonstration. It includes CIBIL-style scores, INR income and loan amounts, DTI, loan-to-income, EMI burden, UPI transaction velocity, utility-payment consistency, gender for audit only, and behavioral/digital risk flags.

**Source and suitability:** reproducibly generated in `generate_credit_data.py`. It does not represent real borrowers and must not be used for real lending decisions.

## Project Structure
```text
project/
├── backend/
│   ├── backend_api.py
│   ├── train_credit_model.py
│   ├── generate_credit_data.py
│   ├── generate_notebook.py
│   ├── model_pipeline.joblib
│   ├── credit_risk_dataset.csv
│   ├── batch_applications_template.csv
│   └── requirements.txt
├── frontend/
│   ├── index.html
│   ├── styles.css
│   └── app.js
├── Explainable_Credit_Risk_System.ipynb
├── Explainable_Credit_Risk_System.executed.ipynb
└── README.md
```

## Installation
```powershell
cd B:\CSB305\1
python -m pip install -r backend\requirements.txt
```

## Train and Generate Notebook
```powershell
cd backend
python generate_credit_data.py
python train_credit_model.py
python generate_notebook.py
```

Training exports `model_pipeline.joblib`, `model_results.json`, `model_comparison.csv`, `fairness_audit.csv`, and `shap_summary.png`.

## Run the Application
```powershell
cd backend
python -m uvicorn backend_api:app --host 127.0.0.1 --port 8000
```
Open a second terminal:
```powershell
cd frontend
python -m http.server 8080
```
Open `http://127.0.0.1:8080/index.html`.

## API
- `GET /health`: model and API health
- `POST /predict`: one applicant prediction
- `POST /predict/batch`: up to 500 applicants
- `POST /applications/demo`: optional API-only demo endpoint that rechecks a supplied risk profile and returns a demo reference; the frontend does not collect personal details or call this endpoint.

Example:
```powershell
$body = @{
  age=32
  gender="Prefer not to say"
  monthly_income_inr=85000
  loan_amount_inr=500000
  loan_tenure_months=36
  credit_score=745
  existing_emi_inr=12000
  credit_utilization_pct=28
  num_late_payments_12m=0
  employment_years=5.5
  cashflow_volatility_index=0.22
  upi_transaction_velocity=28
  utility_payment_consistency=0.82
} | ConvertTo-Json
Invoke-RestMethod http://127.0.0.1:8000/predict -Method Post -ContentType application/json -Body $body
```

## Frontend Features
- Live FastAPI prediction and offline fallback
- Indicative EMI/repayment estimate for low-risk results
- Provider-specific demo application preview with project-only eligibility checks, simulated outcomes, and next-step guidance; no lender application is submitted
- Official external information links for TrueBalance, mPokket, slice, and FinCrop
- Browser-local history dashboard for demo application summaries (stores no contact details)
- Chart.js probability chart
- Official backend SHAP-style feature impacts
- Personalized guidance for future applications, based on affordability, repayment history, credit utilization and stability indicators (not a guarantee of approval)
- Demo policy guardrail: scores below 600 are declined regardless of model probability, with the reason shown in single and batch results
- Batch CSV upload
- Browser-generated PDF loan decision report

## Reproducibility
All random processes use fixed seed `42`. Stratified train/validation/test partitions prevent target leakage. Preprocessing is fitted inside the exported pipeline and reapplied by FastAPI.

## Deployment and Limitations
This project is locally runnable. Azure/cloud deployment was not performed because no subscription/resource credentials were supplied. The synthetic dataset is not suitable for production lending. Gender is excluded from model features and retained only for fairness auditing.

The application result and displayed offer are educational estimates only. Approval is not a lending commitment: a real lender must perform document, identity, affordability, regulatory and underwriting checks. The 600 minimum score is an explicit classroom-demo policy, not a universal lender rule. The demo preview uses this project's model and policy, not a provider's private eligibility criteria. Contact fields remain in the browser, are not saved, and are not sent to the risk API; only the financial profile is sent to the local API. The optional demo API endpoint returns a reference only; it deliberately does not save or transmit applicant information to a lender.

The frontend links to provider sites for independent product research and is not affiliated with or endorsed by those providers. Verify current terms, eligibility, and the authenticity of any app before sharing personal or financial information.
