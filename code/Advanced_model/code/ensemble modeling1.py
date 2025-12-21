
# Two-Model Stacking: Random Forest + XGBoost → Ridge Regression (Level-2)


import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    confusion_matrix, precision_score, recall_score, f1_score, roc_auc_score
)
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

# STEP 0 — Load Data + Train/Test Split
df = pd.read_csv("../../../Data/processed_data/processed_data.csv")

# delete track, uri columns
drop_cols = ["track", "uri"]
existing_drop_cols = [c for c in drop_cols if c in df.columns]

if existing_drop_cols:
    print(f"\ndelete columns: {existing_drop_cols}")
    df = df.drop(existing_drop_cols, axis=1)
else:
    print("\nno columns to delete")


# feature engineering
if set(["energy", "acousticness"]).issubset(df.columns):
    df["energy_acoustic"] = df["energy"] * df["acousticness"]


cat_cols = df.select_dtypes(include=["object"]).columns.tolist()
for col in cat_cols:
    freq = df[col].value_counts(normalize=True)
    df[col] = df[col].replace(freq[freq < 0.01].index, "Other")

X = df.drop("target", axis=1)
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# STEP 1 — Preprocessing
cat_cols = X.select_dtypes(include=["object"]).columns.tolist()

preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)
    ],
    remainder="passthrough"
)


# STEP 2 — Base models with your BEST PARAMETERS

rf_best = RandomForestClassifier(
    max_depth=20,
    max_features="sqrt",
    min_samples_leaf=1,
    min_samples_split=2,
    n_estimators=500,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

xgb_best = XGBClassifier(
    colsample_bytree=0.8,
    learning_rate=0.05,
    max_depth=8,
    n_estimators=400,
    subsample=0.8,
    objective="binary:logistic",
    eval_metric="logloss",
    random_state=42,
    n_jobs=-1
)

pipeline_rf = Pipeline([
    ("preprocess", preprocessor),
    ("rf", rf_best)
])

pipeline_xgb = Pipeline([
    ("preprocess", preprocessor),
    ("xgb", xgb_best)
])

# STEP 3 — Out-of-Fold (OOF) Predictions
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

oof_rf = np.zeros(len(X_train))
oof_xgb = np.zeros(len(X_train))

for train_idx, valid_idx in skf.split(X_train, y_train):
    X_tr, X_val = X_train.iloc[train_idx], X_train.iloc[valid_idx]
    y_tr = y_train.iloc[train_idx]

    # RF
    pipeline_rf.fit(X_tr, y_tr)
    oof_rf[valid_idx] = pipeline_rf.predict_proba(X_val)[:, 1]

    # XGB
    pipeline_xgb.fit(X_tr, y_tr)
    oof_xgb[valid_idx] = pipeline_xgb.predict_proba(X_val)[:, 1]

stack_train = np.column_stack([oof_rf, oof_xgb])


# STEP 4 — Train Ridge as level-2 model
ridge = Ridge(alpha=1.0)
ridge.fit(stack_train, y_train)


# STEP 5 — Test-Time Stacking
rf_test_pred = pipeline_rf.fit(X_train, y_train).predict_proba(X_test)[:, 1]
xgb_test_pred = pipeline_xgb.fit(X_train, y_train).predict_proba(X_test)[:, 1]

stack_test = np.column_stack([rf_test_pred, xgb_test_pred])

final_pred_proba = ridge.predict(stack_test)
final_pred = (final_pred_proba > 0.5).astype(int)


# STEP 5.5 — Print Ridge Stacking Weights
print("\n================ STACKING WEIGHTS (Ridge Level-2) ================\n")

print("Ridge Coefficients (weights):")
print(f"  RF weight:  {ridge.coef_[0]:.4f}")
print(f"  XGB weight: {ridge.coef_[1]:.4f}")

print("\nRidge Intercept (bias term):")
print(f"  Intercept:  {ridge.intercept_:.4f}")


# STEP 6 — Final Metrics
print("\n================ STACKING RESULTS (Test Set) ================\n")

cm = confusion_matrix(y_test, final_pred)
print("Confusion Matrix:\n", cm)

precision = precision_score(y_test, final_pred)
recall = recall_score(y_test, final_pred)
f1 = f1_score(y_test, final_pred)
auc = roc_auc_score(y_test, final_pred_proba)

print(f"\nPrecision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1 Score:  {f1:.4f}")
print(f"ROC AUC:   {auc:.4f}")