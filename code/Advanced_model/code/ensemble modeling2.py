
# STACKING: XGBoost + SVM → Logistic Regression (Meta Learner)

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.metrics import (
    confusion_matrix, precision_score, recall_score, f1_score, roc_auc_score
)

# STEP 0 — Load & Feature Engineering 

df = pd.read_csv("../../../Data/processed_data/processed_data.csv")

# delete unnecessary columns
drop_cols = ["track", "uri"]
df = df.drop([c for c in drop_cols if c in df.columns], axis=1)

# interaction features
if set(["energy", "acousticness"]).issubset(df.columns):
    df["energy_acoustic"] = df["energy"] * df["acousticness"]

# rare category handling
cat_cols = df.select_dtypes(include=["object"]).columns.tolist()
for col in cat_cols:
    freq = df[col].value_counts(normalize=True)
    rare_vals = freq[freq < 0.01].index
    df[col] = df[col].replace(rare_vals, "Other")

# split features and labels
X = df.drop("target", axis=1)
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# STEP 1 — Preprocessing for Models
num_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
cat_cols = X.select_dtypes(include=["object"]).columns.tolist()

preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ("num", StandardScaler(), num_cols)
    ]
)

# STEP 2 — Base Models (Using your best parameters)
xgb_best = XGBClassifier(
    colsample_bytree=0.8,
    learning_rate=0.05,
    max_depth=8,
    n_estimators=400,
    subsample=0.8,
    objective="binary:logistic",
    eval_metric="logloss",
    random_state=42,
    use_label_encoder=False
)

svm_best = SVC(
    C=5,
    gamma=0.05,
    kernel="rbf",
    probability=True
)

pipeline_xgb = Pipeline([
    ("preprocess", preprocessor),
    ("xgb", xgb_best)
])

pipeline_svm = Pipeline([
    ("preprocess", preprocessor),
    ("svm", svm_best)
])

# STEP 3 — Out-of-Fold Predictions (For stacking training)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

oof_xgb = np.zeros(len(X_train))
oof_svm = np.zeros(len(X_train))

for train_idx, valid_idx in skf.split(X_train, y_train):
    X_tr, X_val = X_train.iloc[train_idx], X_train.iloc[valid_idx]
    y_tr = y_train.iloc[train_idx]

    # XGB OOF
    pipeline_xgb.fit(X_tr, y_tr)
    oof_xgb[valid_idx] = pipeline_xgb.predict_proba(X_val)[:, 1]

    # SVM OOF
    pipeline_svm.fit(X_tr, y_tr)
    oof_svm[valid_idx] = pipeline_svm.predict_proba(X_val)[:, 1]

stack_train = np.column_stack([oof_xgb, oof_svm])

# STEP 4 — Train Meta Learner (Logistic Regression)
meta = LogisticRegression()
meta.fit(stack_train, y_train)

# STEP 5 — Test-Time Predictions
pipeline_xgb.fit(X_train, y_train)
pipeline_svm.fit(X_train, y_train)

xgb_test_pred = pipeline_xgb.predict_proba(X_test)[:, 1]
svm_test_pred = pipeline_svm.predict_proba(X_test)[:, 1]

stack_test = np.column_stack([xgb_test_pred, svm_test_pred])

final_proba = meta.predict_proba(stack_test)[:, 1]
final_pred = (final_proba > 0.5).astype(int)

# STEP 6 — Final Evaluation
cm = confusion_matrix(y_test, final_pred)
precision = precision_score(y_test, final_pred)
recall = recall_score(y_test, final_pred)
f1 = f1_score(y_test, final_pred)
auc = roc_auc_score(y_test, final_proba)

print("\n================ STACKING RESULTS (XGB + SVM) ================\n")
print("Confusion Matrix:\n", cm)
print(f"\nPrecision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1 Score:  {f1:.4f}")
print(f"ROC AUC:   {auc:.4f}")