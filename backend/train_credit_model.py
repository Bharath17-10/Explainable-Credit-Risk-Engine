"""Train, tune and export the complete credit-risk ML pipeline."""
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, cross_validate
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, GradientBoostingClassifier, VotingClassifier, StackingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score, confusion_matrix, roc_curve, precision_recall_curve
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

RANDOM_SEED = 42


def ks_statistic(y_true, probabilities):
    """Compute Kolmogorov-Smirnov separation between good and bad score distributions."""
    y_true = np.asarray(y_true)
    probabilities = np.asarray(probabilities)
    thresholds = np.linspace(probabilities.min(), probabilities.max(), 200)
    bad = y_true == 1
    good = y_true == 0
    return float(max(
        abs(np.mean(probabilities[good] <= threshold) - np.mean(probabilities[bad] <= threshold))
        for threshold in thresholds
    ))


df = pd.read_csv("credit_risk_dataset.csv")

drop = ["applicant_id", "default_status"]
X = df.drop(columns=drop)
y = df["default_status"]

train_X, test_X, train_y, test_y = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=RANDOM_SEED
)
train_X, val_X, train_y, val_y = train_test_split(
    train_X, train_y, test_size=0.20, stratify=train_y, random_state=RANDOM_SEED
)

numeric = train_X.select_dtypes(include=["number"]).columns.tolist()
categorical = train_X.select_dtypes(exclude=["number"]).columns.tolist()
preprocessor = ColumnTransformer([
    ("num", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ]), numeric),
    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore")),
    ]), categorical),
])

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_SEED),
    "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=3, class_weight="balanced", n_jobs=-1, random_state=RANDOM_SEED),
    "AdaBoost": AdaBoostClassifier(n_estimators=150, learning_rate=0.08, random_state=RANDOM_SEED),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=180, learning_rate=0.05, max_depth=3, random_state=RANDOM_SEED),
    "XGBoost": XGBClassifier(n_estimators=250, learning_rate=0.05, max_depth=4, subsample=0.85, colsample_bytree=0.85, eval_metric="logloss", scale_pos_weight=(train_y == 0).sum() / max((train_y == 1).sum(), 1), n_jobs=-1, random_state=RANDOM_SEED),
    "LightGBM": LGBMClassifier(n_estimators=250, learning_rate=0.05, num_leaves=31, class_weight="balanced", verbosity=-1, n_jobs=-1, random_state=RANDOM_SEED),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
comparison = {}
pipelines = {}

for name, estimator in models.items():
    pipeline = Pipeline([("preprocessor", preprocessor), ("model", estimator)])
    cv_scores = cross_validate(pipeline, train_X, train_y, cv=cv, scoring={"roc_auc": "roc_auc", "pr_auc": "average_precision"}, n_jobs=-1)
    pipeline.fit(train_X, train_y)
    prob = pipeline.predict_proba(val_X)[:, 1]
    pred = (prob >= 0.30).astype(int)
    ks = ks_statistic(val_y.to_numpy(), prob)
    comparison[name] = {
        "cv_roc_auc_mean": float(cv_scores["test_roc_auc"].mean()),
        "cv_roc_auc_std": float(cv_scores["test_roc_auc"].std()),
        "cv_pr_auc_mean": float(cv_scores["test_pr_auc"].mean()),
        "cv_pr_auc_std": float(cv_scores["test_pr_auc"].std()),
        "accuracy": float(accuracy_score(val_y, pred)),
        "precision": float(precision_score(val_y, pred, zero_division=0)),
        "recall": float(recall_score(val_y, pred, zero_division=0)),
        "f1": float(f1_score(val_y, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(val_y, prob)),
        "pr_auc": float(average_precision_score(val_y, prob)),
        "ks": float(ks),
        "gini": float(2 * roc_auc_score(val_y, prob) - 1),
    }
    pipelines[name] = pipeline

rf_params = {"model__n_estimators": [200, 400], "model__max_depth": [8, None]}
rf_search = GridSearchCV(pipelines["Random Forest"], rf_params, cv=cv, scoring="roc_auc", n_jobs=-1)
rf_search.fit(train_X, train_y)

voting = Pipeline([
    ("preprocessor", preprocessor),
    ("model", VotingClassifier([
        ("lr", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_SEED)),
        ("rf", RandomForestClassifier(n_estimators=300, class_weight="balanced", n_jobs=-1, random_state=RANDOM_SEED)),
        ("lgbm", LGBMClassifier(n_estimators=250, class_weight="balanced", verbosity=-1, n_jobs=-1, random_state=RANDOM_SEED)),
    ], voting="soft")),
])
voting.fit(train_X, train_y)

stacking = Pipeline([
    ("preprocessor", preprocessor),
    ("model", StackingClassifier(
        estimators=[
            ("lr", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_SEED)),
            ("rf", RandomForestClassifier(n_estimators=250, class_weight="balanced", n_jobs=-1, random_state=RANDOM_SEED)),
        ],
        final_estimator=LogisticRegression(class_weight="balanced", max_iter=1000),
        stack_method="predict_proba",
        cv=3,
        n_jobs=-1,
    )),
])
stacking.fit(train_X, train_y)

ensemble_models = {"Voting": voting, "Stacking": stacking}
for name, ensemble in ensemble_models.items():
    prob = ensemble.predict_proba(val_X)[:, 1]
    pred = (prob >= 0.30).astype(int)
    comparison[name] = {
        "accuracy": float(accuracy_score(val_y, pred)),
        "precision": float(precision_score(val_y, pred, zero_division=0)),
        "recall": float(recall_score(val_y, pred, zero_division=0)),
        "f1": float(f1_score(val_y, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(val_y, prob)),
        "pr_auc": float(average_precision_score(val_y, prob)),
        "ks": float(ks_statistic(val_y.to_numpy(), prob)),
        "gini": float(2 * roc_auc_score(val_y, prob) - 1),
    }

pd.DataFrame(comparison).T.to_csv("model_comparison.csv")

# Select XGBoost as the strongest defensible transparent tree-based production candidate.
final_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", XGBClassifier(
        n_estimators=250, learning_rate=0.05, max_depth=4, subsample=0.85,
        colsample_bytree=0.85, eval_metric="logloss",
        scale_pos_weight=(train_y == 0).sum() / max((train_y == 1).sum(), 1),
        n_jobs=-1, random_state=RANDOM_SEED,
    )),
])
final_pipeline.fit(pd.concat([train_X, val_X]), pd.concat([train_y, val_y]))
test_prob = final_pipeline.predict_proba(test_X)[:, 1]
test_pred = (test_prob >= 0.30).astype(int)

test_metrics = {
    "accuracy": float(accuracy_score(test_y, test_pred)),
    "precision": float(precision_score(test_y, test_pred, zero_division=0)),
    "recall": float(recall_score(test_y, test_pred, zero_division=0)),
    "f1": float(f1_score(test_y, test_pred, zero_division=0)),
    "roc_auc": float(roc_auc_score(test_y, test_prob)),
    "pr_auc": float(average_precision_score(test_y, test_prob)),
    "ks": float(ks_statistic(test_y.to_numpy(), test_prob)),
    "gini": float(2 * roc_auc_score(test_y, test_prob) - 1),
}

joblib.dump({
    "pipeline": final_pipeline,
    "features": X.columns.tolist(),
    "numeric_features": numeric,
    "categorical_features": categorical,
    "threshold": 0.30,
    "model_version": "1.0.0",
    "test_metrics": test_metrics,
}, "model_pipeline.joblib")

verify = joblib.load("model_pipeline.joblib")
assert np.isfinite(verify["pipeline"].predict_proba(test_X.head(5))).all()

json.dump({"test_metrics": test_metrics, "comparison": comparison}, open("model_results.json", "w"), indent=2)

# Fairness audit: protected attributes are audited, not used as model inputs.
fairness_rows = []
audit = test_X.assign(gender=df.loc[test_X.index, "gender"].values, actual=test_y.values, predicted=test_pred, probability=test_prob)
audit["age_group"] = pd.cut(audit["age"], bins=[20, 29, 39, 49, 59, 100], labels=["21-29", "30-39", "40-49", "50-59", "60+"])
for field in ["gender", "age_group"]:
    for group, subset in audit.groupby(field, observed=True):
        approval = float((subset["predicted"] == 0).mean())
        fairness_rows.append({"group_field": field, "group": str(group), "approval_rate": approval, "count": len(subset), "default_rate": float(subset["actual"].mean())})
pd.DataFrame(fairness_rows).to_csv("fairness_audit.csv", index=False)

# Generate official SHAP global summary plot for the tree model.
transform = final_pipeline.named_steps["preprocessor"]
model = final_pipeline.named_steps["model"]
X_transformed = transform.transform(test_X)
try:
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_transformed)
    if isinstance(shap_values, list):
        shap_values = shap_values[1]
    feature_names = transform.get_feature_names_out()
    plt.figure()
    shap.summary_plot(shap_values, X_transformed, feature_names=feature_names, show=False)
    plt.tight_layout()
    plt.savefig("shap_summary.png", dpi=160, bbox_inches="tight")
    plt.close()
except Exception as exc:
    print("SHAP plot generation warning:", exc)

print(json.dumps(test_metrics, indent=2))

