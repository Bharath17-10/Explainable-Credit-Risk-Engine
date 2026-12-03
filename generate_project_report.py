"""Generate a concise PDF technical report from actual model experiment artifacts."""
import json
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image


PROJECT_DIR = Path(__file__).resolve().parent
BACKEND_DIR = PROJECT_DIR / "backend"

with (BACKEND_DIR / "model_results.json").open(encoding="utf-8") as results_file:
    results = json.load(results_file)
fairness = pd.read_csv(BACKEND_DIR / "fairness_audit.csv")
comparison = pd.DataFrame(results["comparison"]).T

doc = SimpleDocTemplate(str(PROJECT_DIR / "CSB305_Technical_Project_Report.pdf"), pagesize=A4)
styles = getSampleStyleSheet()
story = [
    Paragraph("Explainable Real-Time Loan Default & Credit Risk Assessment System", styles["Title"]),
    Spacer(1, 12),
    Paragraph("CSB305 Final Project Technical Report", styles["Heading2"]),
]

sections = [
    ("1. Abstract",
     "This project predicts consumer-loan default probability using an Indian-context synthetic dataset of 5,000 applicants, complete preprocessing, multiple classifiers, cross-validation, tuning, ensemble models, SHAP explainability and a working FastAPI/frontend application."),
    ("2. Problem Statement",
     "Loan defaults affect lenders and borrowers. The model supports underwriting by estimating the probability that an applicant will default. It is a classification task with default_status as the target."),
    ("3. Dataset",
     "The reproducibly generated dataset contains INR income and loan amounts, CIBIL-style credit scores, DTI, loan-to-income, EMI burden, UPI activity, utility-payment consistency, tenure and behavioral flags. Gender is retained only for fairness audit and is not used as an input feature."),
    ("4. Preprocessing",
     "A leakage-safe ColumnTransformer applies median imputation and standard scaling to numerical features, plus most-frequent imputation and one-hot encoding to categorical features. The complete fitted pipeline is exported."),
    ("5. Machine Learning",
     "Models include Logistic Regression, Random Forest, AdaBoost, Gradient Boosting, XGBoost and LightGBM. Voting and Stacking ensembles are also evaluated."),
    ("6. Results",
     "Results below are generated from the untouched test set or validation/experiment artifacts."),
    ("7. Indicative Loan Application Flow",
     "An approved model result displays an illustrative EMI and repayment estimate and unlocks a demo application-details form. The API rechecks approval and matching amount/tenure. It returns a demonstration reference only; it does not store personal data or submit an application to a lender. The browser history dashboard can show multiple demo applications and stores only non-sensitive summary fields locally."),
    ("8. Data Quality, EDA and Feature Engineering",
     "The notebook inspects dimensions, data types, missing values, duplicates, valid ranges and target balance, then reports rows before and after cleaning. EDA includes target and feature distributions, feature-target relationships, a correlation heatmap, outlier-oriented boxplots and domain-specific financial relationships. Derived features include loan-to-income, EMI burden, behavioral-risk and digital-risk indicators. Each required chart is titled, labelled and followed by an interpretation."),
    ("9. Validation, Tuning and Ensemble Learning",
     "A fixed stratified train/validation/test split prevents test-set selection. Five-fold stratified cross-validation reports mean and standard deviation. GridSearchCV tunes Random Forest using CV only. Individual models are compared with Voting, Stacking, Random Forest and boosting methods; model-diversity analysis uses prediction disagreement/correlation."),
    ("10. Error Analysis and Final Selection",
     "The final test evaluation includes confusion-matrix counts, false-positive and false-negative analysis, ROC and precision-recall curves, and a learning curve. XGBoost is selected using discrimination, generalisation, interpretability, complexity and deployment evidence rather than a single metric."),
    ("11. API, UI, Integration and Reproducibility",
     "FastAPI loads the saved artifact once and exposes /health and /predict with structured JSON, confidence, validation and errors. The browser UI sends real user input to the API and displays the returned result. The repository includes requirements, README, fixed seeds, relative paths, dataset, notebook, model, backend and frontend."),
]
for title, text in sections:
    story.extend([Paragraph(title, styles["Heading2"]), Paragraph(text, styles["BodyText"]), Spacer(1, 8)])

test_metrics = results["test_metrics"]
metric_rows = [["Metric", "Untouched Test Result"]]
metric_rows += [[key, f"{value:.4f}"] for key, value in test_metrics.items()]
table = Table(metric_rows, repeatRows=1)
table.setStyle(TableStyle([
    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e40af")),
    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
    ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
]))
story.extend([table, Spacer(1, 10)])

story.append(Paragraph("Model Comparison (Validation and Ensemble Evidence)", styles["Heading2"]))
comparison_rows = [["Model", "ROC-AUC", "PR-AUC", "F1"]]
for model, row in comparison.iterrows():
    comparison_rows.append([
        model,
        f"{row.get('roc_auc', float('nan')):.4f}",
        f"{row.get('pr_auc', float('nan')):.4f}",
        f"{row.get('f1', float('nan')):.4f}",
    ])
comparison_table = Table(comparison_rows, repeatRows=1)
comparison_table.setStyle(TableStyle([
    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#334155")),
    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
    ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
]))
story.extend([comparison_table, Spacer(1, 10)])

story.extend([
    Paragraph("8. Explainability", styles["Heading2"]),
    Paragraph("Official SHAP TreeExplainer is used for local feature contributions and global feature summary. SHAP establishes model influence, not causation."),
])
try:
    story.extend([Image(str(BACKEND_DIR / "shap_summary.png"), width=480, height=260), Spacer(1, 8)])
except Exception:
    pass

story.extend([
    Paragraph("9. Fairness Audit", styles["Heading2"]),
    Paragraph("Approval rates were measured across gender and age groups. The audit is descriptive and protected attributes were not included in model features."),
])
fair_rows = [["Field", "Group", "Approval Rate", "Count"]]
for _, row in fairness.iterrows():
    fair_rows.append([row["group_field"], row["group"], f"{row['approval_rate']:.3f}", str(row["count"])])
fair_table = Table(fair_rows, repeatRows=1)
fair_table.setStyle(TableStyle([
    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#334155")),
    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
    ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
]))
story.extend([fair_table, Spacer(1, 10)])

story.extend([
    Paragraph("12. References and Evidence", styles["Heading2"]),
    Paragraph("Dataset provenance: the included dataset is reproducibly generated by backend/generate_credit_data.py for classroom demonstration and is explicitly synthetic; it has no external Kaggle/UCI/government citation. Scikit-learn documentation is the methodological reference for pipelines, cross-validation, GridSearchCV and permutation importance; SHAP documentation is the reference for TreeExplainer. Faculty approval and cloud deployment are external evidence items and are not claimed by this report."),
    Paragraph("13. Limitations", styles["Heading2"]),
    Paragraph("The dataset is synthetic, threshold 0.30 is a model-development choice rather than a banking policy, and real deployments require regulated validation, drift monitoring, calibration and human review."),
    Paragraph("14. Future Improvements", styles["Heading2"]),
    Paragraph("Add real approved bureau data, bias mitigation, probability calibration, adverse-action governance, rate monitoring, authentication, audit logging and deployment CI/CD."),
    Paragraph("15. Architecture", styles["Heading2"]),
    Paragraph("Dataset -> Jupyter preprocessing/training -> model_pipeline.joblib -> FastAPI /predict and /predict/batch -> Chart.js frontend -> PDF report."),
    Paragraph("16. Conclusion", styles["Heading2"]),
    Paragraph("The project implements a complete ML lifecycle and working application, but conclusions are limited to the supplied synthetic data."),
])

doc.build(story)
print("Created CSB305_Technical_Project_Report.pdf")
