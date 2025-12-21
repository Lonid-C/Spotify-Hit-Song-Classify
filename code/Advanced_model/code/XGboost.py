
# XGBoost Optimization Pipeline: Train/Test Evaluation Version

import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)
from xgboost import XGBClassifier


# STEP 0: Load Data + Train/Test Split
df = pd.read_csv("../../../Data/processed_data/processed_data.csv")

# STEP 0.1 delete unnecessary columns
drop_cols = ["track", "uri"]
existing_drop_cols = [c for c in drop_cols if c in df.columns]

if existing_drop_cols:
    print(f"\ndelete columns: {existing_drop_cols}")
    df = df.drop(existing_drop_cols, axis=1)
else:
    print("\nno columns to delete")

# STEP 0.2 Feature Engineering

if set(["energy", "acousticness"]).issubset(df.columns):
    df["energy_acoustic"] = df["energy"] * df["acousticness"]

cat_cols = df.select_dtypes(include=["object"]).columns.tolist()
print(f"\ncategorical columns: {cat_cols}")
print(f"number of categorical columns: {len(cat_cols)}")

processed_cols = []
for col in cat_cols:
    freq = df[col].value_counts(normalize=True)
    rare_vals = freq[freq < 0.01].index
    if len(rare_vals) > 0:
        df[col] = df[col].replace(rare_vals, "Other")
        processed_cols.append(col)
        print(f"  ✓ {col}: processed {len(rare_vals)} rare values")


X = df.drop("target", axis=1)
y = df["target"]

# split features and labels
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# STEP 1: Preprocessing
num_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
cat_cols = X.select_dtypes(include=["object"]).columns.tolist()

categorical_transformer = Pipeline(steps=[
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("cat", categorical_transformer, cat_cols)
    ],
    remainder="passthrough"
)

# STEP 2: XGBoost + GridSearchCV
xgb = XGBClassifier(
    objective="binary:logistic",
    eval_metric="logloss",
    use_label_encoder=False,
    n_jobs=-1,
    random_state=42
)

param_grid = {
    "xgb__n_estimators": [450, 400, 500],
    "xgb__max_depth": [4, 6, 8],
    "xgb__learning_rate": [0.05, 0.1],
    "xgb__subsample": [0.8, 1.0],
    "xgb__colsample_bytree": [0.8, 1.0]
}

pipeline = Pipeline(steps=[
    ("preprocess", preprocessor),
    ("xgb", xgb)
])

grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    scoring="f1",
    cv=5,
    n_jobs=-1,
    verbose=2
)

print("Running XGBoost GridSearch... ⏳")
grid_search.fit(X_train, y_train)
print("Done! 🎉")

print("\n================ Best Model Info ================\n")
print("Best Parameters:", grid_search.best_params_)
print("Best CV F1 Score:", grid_search.best_score_)

best_model = grid_search.best_estimator_

# STEP 3: Evaluate on TEST SET
y_pred = best_model.predict(X_test)
y_proba = best_model.predict_proba(X_test)[:, 1]

# confusion matrix
cm = confusion_matrix(y_test, y_pred)
print("\n================ CONFUSION MATRIX (Test Set) ================\n")
print(cm)

# precision / recall / f1 / auc
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
auc = roc_auc_score(y_test, y_proba)

print("\n================ FINAL PERFORMANCE on TEST SET ================\n")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1 Score:  {f1:.4f}")
print(f"ROC AUC:   {auc:.4f}")