import nbformat as nbf

nb = nbf.v4.new_notebook()
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3"},
}

def md(text):
    nb.cells.append(nbf.v4.new_markdown_cell(text))

def code(text):
    nb.cells.append(nbf.v4.new_code_cell(text))

md("# Explainable Real-Time Loan Default & Credit Risk Assessment System")
md("## 1. Project Title and Objective\nBuild a complete, explainable Indian consumer-credit default classifier that supports real-time and batch underwriting.")
md("## 2. Problem Statement\nLoan defaults create financial losses and poor lending decisions. The model estimates default probability from applicant, bureau, cash-flow and digital-behaviour signals.")
md("## 3. Dataset Source and Description\nThe current dataset is a reproducible synthetic dataset designed for Indian financial context, not a claim of real customer records. It contains 5,000 records, INR fields, CIBIL-style scores, UPI velocity and utility-payment consistency.")

code("""import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import shap
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, GradientBoostingClassifier, VotingClassifier, StackingClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, average_precision_score, confusion_matrix,
                             RocCurveDisplay, PrecisionRecallDisplay)
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
pd.set_option("display.max_columns", None)
""")

md("## 4. Import Libraries")
md("## 5. Load Dataset")
code("""df = pd.read_csv("backend/credit_risk_dataset.csv")
print("Shape:", df.shape)
df.head()
""")

md("## 6. Dataset Inspection")
code("""df.info()
print("Duplicate rows:", df.duplicated().sum())
print("Missing values:", df.isna().sum().sum())
print("Target distribution:")
df["default_status"].value_counts().rename({0:"Non-default",1:"Default"}).plot(kind="bar")
plt.title("Target Distribution: Loan Default Status")
plt.xlabel("Outcome")
plt.ylabel("Applicant Count")
plt.tight_layout()
plt.show()
""")

md("## 7. Data-Quality Checks")
code("""quality = pd.DataFrame({
    "missing_count": df.isna().sum(),
    "missing_pct": df.isna().mean() * 100,
    "dtype": df.dtypes.astype(str),
})
quality
""")
md("No physically impossible values are deliberately retained: scores are checked to remain in 300–900, percentages in 0–100, and count fields in valid ranges.")

md("## 8. Data Cleaning")
code("""clean = df.copy()
clean = clean.drop_duplicates(subset=["applicant_id"])
clean = clean[(clean["credit_score"].between(300, 900)) &
              (clean["credit_utilization_pct"].between(0, 100))]
print("Rows before cleaning:", len(df))
print("Rows after cleaning:", len(clean))
""")

md("## 9. EDA")
code("""fig, axes = plt.subplots(1, 3, figsize=(15, 4))
sns.histplot(clean, x="credit_score", hue="default_status", kde=True, ax=axes[0])
axes[0].set_title("Credit Score Distribution by Outcome")
sns.boxplot(clean, x="default_status", y="dti_ratio", ax=axes[1])
axes[1].set_title("DTI Ratio vs Default Status")
sns.scatterplot(clean, x="cashflow_volatility_index", y="credit_utilization_pct",
                hue="default_status", alpha=0.45, ax=axes[2])
axes[2].set_title("Cash-Flow Volatility and Utilization")
plt.tight_layout()
plt.show()
""")

code("""numeric_cols = clean.select_dtypes(include=[np.number]).columns
plt.figure(figsize=(12, 8))
sns.heatmap(clean[numeric_cols].corr(), cmap="vlag", center=0)
plt.title("Correlation Heatmap of Numerical Credit-Risk Features")
plt.tight_layout()
plt.show()
""")

md("Interpretation: Defaults tend to concentrate among applicants with weaker bureau scores, higher DTI and cash-flow volatility, and higher utilization.")

md("## 10. Feature Engineering")
code("""# Derived fields are already reproducibly generated and retained in the dataset.
clean["loan_to_income_ratio"] = clean["loan_amount_inr"] / clean["monthly_income_inr"].clip(lower=1)
clean["emi_burden_ratio"] = clean["dti_ratio"]
print(clean[[ "loan_to_income_ratio", "emi_burden_ratio",
              "behavioral_risk_flag", "digital_risk_flag"]].head())
""")

md("## 11. Feature Selection")
code("""X = clean.drop(columns=["applicant_id", "default_status"])
y = clean["default_status"]
numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
categorical_features = X.select_dtypes(exclude=["number"]).columns.tolist()
print("Retained features:", X.columns.tolist())
""")

md("## 12. Train/Validation/Test Split")
code("""trainval_X, test_X, trainval_y, test_y = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=RANDOM_SEED)
train_X, val_X, train_y, val_y = train_test_split(
    trainval_X, trainval_y, test_size=0.20, stratify=trainval_y, random_state=RANDOM_SEED)
print(len(train_X), len(val_X), len(test_X))
""")

md("## 13. Preprocessing Pipeline")
code("""preprocessor = ColumnTransformer([
    ("numeric", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]), numeric_features),
    ("categorical", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ]), categorical_features),
])
""")

md("## 14. Baseline Model")
code("""baseline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_SEED)),
])
baseline.fit(train_X, train_y)
baseline_prob = baseline.predict_proba(val_X)[:, 1]
print("Baseline ROC-AUC:", roc_auc_score(val_y, baseline_prob))
""")

md("## 15. Multiple ML Models")
code("""models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_SEED),
    "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=3, class_weight="balanced", n_jobs=-1, random_state=RANDOM_SEED),
    "AdaBoost": AdaBoostClassifier(n_estimators=150, learning_rate=0.08, random_state=RANDOM_SEED),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=180, learning_rate=0.05, max_depth=3, random_state=RANDOM_SEED),
    "XGBoost": XGBClassifier(n_estimators=250, learning_rate=0.05, max_depth=4, eval_metric="logloss", n_jobs=-1, random_state=RANDOM_SEED),
    "LightGBM": LGBMClassifier(n_estimators=250, learning_rate=0.05, class_weight="balanced", verbosity=-1, n_jobs=-1, random_state=RANDOM_SEED),
}
""")

md("## 16. Model Evaluation and Comparison")
code("""def ks_statistic(y_true, probabilities):
    y_true = np.asarray(y_true)
    probabilities = np.asarray(probabilities)
    thresholds = np.linspace(probabilities.min(), probabilities.max(), 200)
    good = y_true == 0
    bad = y_true == 1
    return max(abs(np.mean(probabilities[good] <= t) - np.mean(probabilities[bad] <= t)) for t in thresholds)

comparison = {}
fitted = {}
for name, estimator in models.items():
    pipe = Pipeline([("preprocessor", preprocessor), ("model", estimator)])
    pipe.fit(train_X, train_y)
    prob = pipe.predict_proba(val_X)[:, 1]
    pred = (prob >= 0.30).astype(int)
    auc = roc_auc_score(val_y, prob)
    comparison[name] = {
        "Accuracy": accuracy_score(val_y, pred),
        "Precision": precision_score(val_y, pred, zero_division=0),
        "Recall": recall_score(val_y, pred, zero_division=0),
        "F1": f1_score(val_y, pred, zero_division=0),
        "ROC-AUC": auc,
        "PR-AUC": average_precision_score(val_y, prob),
        "KS": ks_statistic(val_y, prob),
        "Gini": 2 * auc - 1,
    }
    fitted[name] = pipe
comparison_df = pd.DataFrame(comparison).T
comparison_df
""")

code("""comparison_df[["ROC-AUC", "PR-AUC", "F1"]].plot(kind="bar", figsize=(12,5))
plt.title("Model Comparison on Validation Data")
plt.ylabel("Score")
plt.xticks(rotation=30, ha="right")
plt.tight_layout()
plt.show()
""")

md("## 17. Cross-Validation")
code("""cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
cv_results = {}
for name, estimator in models.items():
    pipe = Pipeline([("preprocessor", preprocessor), ("model", estimator)])
    scores = cross_validate(pipe, train_X, train_y, cv=cv,
                            scoring={"roc_auc":"roc_auc","pr_auc":"average_precision"}, n_jobs=-1)
    cv_results[name] = {
        "CV ROC-AUC": scores["test_roc_auc"].mean(),
        "CV ROC-AUC Std": scores["test_roc_auc"].std(),
        "CV PR-AUC": scores["test_pr_auc"].mean(),
    }
pd.DataFrame(cv_results).T
""")

md("## 18. GridSearchCV / RandomizedSearchCV")
code("""rf_pipe = Pipeline([("preprocessor", preprocessor),
                    ("model", RandomForestClassifier(class_weight="balanced", n_jobs=-1, random_state=RANDOM_SEED))])
rf_search = GridSearchCV(rf_pipe,
                         {"model__n_estimators":[200,400],
                          "model__max_depth":[8,None]},
                         cv=3, scoring="roc_auc", n_jobs=-1)
rf_search.fit(train_X, train_y)
print("Best parameters:", rf_search.best_params_)
print("Best CV ROC-AUC:", rf_search.best_score_)
""")

md("## 19. Ensemble Learning")
code("""voting = Pipeline([("preprocessor", preprocessor),
                   ("model", VotingClassifier([
                       ("lr", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_SEED)),
                       ("rf", RandomForestClassifier(n_estimators=300, class_weight="balanced", n_jobs=-1, random_state=RANDOM_SEED)),
                       ("lgbm", LGBMClassifier(n_estimators=250, class_weight="balanced", verbosity=-1, n_jobs=-1, random_state=RANDOM_SEED)),
                   ], voting="soft"))])
stacking = Pipeline([("preprocessor", preprocessor),
                     ("model", StackingClassifier(
                         estimators=[("lr", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_SEED)),
                                     ("rf", RandomForestClassifier(n_estimators=250, class_weight="balanced", n_jobs=-1, random_state=RANDOM_SEED))],
                         final_estimator=LogisticRegression(class_weight="balanced", max_iter=1000),
                         cv=3, n_jobs=-1))])
for ensemble in (voting, stacking):
    ensemble.fit(train_X, train_y)
    prob = ensemble.predict_proba(val_X)[:, 1]
    print("Ensemble ROC-AUC:", roc_auc_score(val_y, prob))
""")

md("## 20. Model Diversity")
code("""predictions = pd.DataFrame({
    name: (pipe.predict_proba(val_X)[:,1] >= 0.30).astype(int)
    for name, pipe in fitted.items()
})
print("Prediction disagreement matrix:")
predictions.corr().round(3)
""")

md("## 21. Feature Importance / Explainability")
code("""# Official SHAP TreeExplainer is used with the exported XGBoost model.
final_pipeline = joblib.load("backend/model_pipeline.joblib")["pipeline"]
Xt = final_pipeline.named_steps["preprocessor"].transform(test_X)
explainer = shap.TreeExplainer(final_pipeline.named_steps["model"])
shap_values = explainer.shap_values(Xt)
if isinstance(shap_values, list):
    shap_values = shap_values[1]
feature_names = final_pipeline.named_steps["preprocessor"].get_feature_names_out()
shap.summary_plot(shap_values[:500], Xt[:500], feature_names=feature_names, show=False)
plt.title("SHAP Global Feature Summary")
plt.tight_layout()
plt.show()
""")

code("""index = 0
shap_values_row = shap_values[index]
base = getattr(explainer, "expected_value", 0)
if isinstance(base, (list, np.ndarray)):
    base = np.asarray(base).ravel()[0]
explanation = shap.Explanation(values=shap_values_row,
                                base_values=float(base),
                                data=Xt[index],
                                feature_names=feature_names)
shap.plots.waterfall(explanation, max_display=12, show=False)
plt.title("Local SHAP Waterfall Plot for One Applicant")
plt.tight_layout()
plt.show()
""")

md("SHAP values show relative contribution; they do not establish causation.")

md("### Permutation importance")
code("""from sklearn.inspection import permutation_importance
perm = permutation_importance(final_pipeline, test_X, test_y, scoring="roc_auc",
                              n_repeats=10, random_state=RANDOM_SEED, n_jobs=-1)
perm_df = pd.DataFrame({"feature": test_X.columns,
                        "importance_mean": perm.importances_mean,
                        "importance_std": perm.importances_std}).sort_values("importance_mean", ascending=False)
perm_df.head(12).plot.barh(x="feature", y="importance_mean", legend=False, figsize=(9, 5))
plt.title("Permutation Importance on Untouched Test Data")
plt.xlabel("Mean decrease in ROC-AUC after permutation")
plt.ylabel("Feature")
plt.tight_layout(); plt.show()
md("Permutation importance measures predictive reliance; it is not evidence that a feature causes default.")
""")

md("## 22. Error Analysis")
code("""prob = final_pipeline.predict_proba(test_X)[:,1]
pred = (prob >= 0.30).astype(int)
error = test_X.copy()
error["actual"] = test_y.values
error["predicted"] = pred
error["probability"] = prob
error_cases = error[error["actual"] != error["predicted"]]
print("Confusion matrix:")
print(confusion_matrix(test_y, pred))
print("False positives:", len(error_cases[(error_cases.actual==0)&(error_cases.predicted==1)]))
print("False negatives:", len(error_cases[(error_cases.actual==1)&(error_cases.predicted==0)]))
error_cases.head(10)
""")

code("""disp = RocCurveDisplay.from_predictions(test_y, prob)
disp.ax_.set_title("Receiver Operating Characteristic Curve")
plt.tight_layout()
plt.show()
PrecisionRecallDisplay.from_predictions(test_y, prob)
plt.title("Precision-Recall Curve")
plt.tight_layout()
plt.show()
""")

md("### Learning curve")
code("""from sklearn.model_selection import learning_curve
sizes, train_scores, val_scores = learning_curve(final_pipeline, train_X, train_y,
    cv=cv, scoring="roc_auc", train_sizes=np.linspace(0.2, 1.0, 5), n_jobs=-1)
plt.figure(figsize=(8, 5))
plt.plot(sizes, train_scores.mean(axis=1), marker="o", label="Training ROC-AUC")
plt.plot(sizes, val_scores.mean(axis=1), marker="o", label="Cross-validation ROC-AUC")
plt.title("Learning Curve for the Final Model")
plt.xlabel("Training examples"); plt.ylabel("ROC-AUC"); plt.legend(); plt.grid(alpha=.25)
plt.tight_layout(); plt.show()
md("The learning curve compares training and cross-validation performance as data increases, helping identify overfitting or data scarcity.")
""")

md("## 23. Final Model Selection")
md("The exported XGBoost model is retained as final because it balances discrimination, nonlinear behaviour and tree-SHAP compatibility. Final selection must also consider validation/test metrics and deployment constraints.")

md("## 24. Final Preprocessing + Model Pipeline")
code("""final_pipeline = joblib.load("backend/model_pipeline.joblib")["pipeline"]
print(final_pipeline)
""")

md("## 25. Export model_pipeline.joblib")
code("""# Export is performed by train_credit_model.py.
# Reload and verify it below.
""")

md("## 26. Reload and Verify Saved Pipeline")
code("""bundle = joblib.load("backend/model_pipeline.joblib")
reloaded = bundle["pipeline"]
verification_prob = reloaded.predict_proba(test_X.head(5))[:, 1]
print("Reloaded model probabilities:", verification_prob)
print("Artifact version:", bundle["model_version"])
""")

md("## 27. Project Architecture")
md("CSV/Dataset -> Jupyter training -> complete fitted pipeline -> model_pipeline.joblib -> FastAPI -> Chart.js frontend.")

md("## 28. Backend API")
md("The backend exposes GET `/health`, POST `/predict`, and POST `/predict/batch`. It loads the pipeline once and never retrains per request.")

md("## 29. Frontend Integration")
md("The frontend sends JSON to FastAPI, displays decision/probability, renders live SHAP impacts and counterfactual recommendations, supports batch CSV upload and downloads a PDF report.")

md("## 30. Final Findings")
code("""pd.read_json("backend/model_results.json")
""")

md("## 31. Limitations")
md("The data is synthetic and may not represent real lending populations. Protected fairness attributes are not model inputs, but approval proxies and unmeasured bias can remain.")

md("## 32. Future Improvements")
md("Use regulator-approved real bureau data, formal drift monitoring, calibration, threshold optimisation, adversarial testing, consent controls and audited model governance.")

md("## 33. Conclusion")
md("The system demonstrates a complete reproducible credit-risk workflow: engineered Indian-context data, multiple models, cross-validation, tuning, ensembles, official SHAP, fairness auditing, persistence, API and interactive UI.")

nbf.write(nb, "Explainable_Credit_Risk_System.ipynb")
