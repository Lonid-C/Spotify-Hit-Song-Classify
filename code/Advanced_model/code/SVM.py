# SVM Pipeline: GridSearch + Train/Test Evaluation

import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

# STEP 0: Load Data
df = pd.read_csv("../../../Data/processed_data/processed_data.csv")

# STEP 0.1 Drop unwanted columns
drop_cols = ["track", "uri"]
existing_drop_cols = [c for c in drop_cols if c in df.columns]

if existing_drop_cols:
    print(f"\ndelete columns: {existing_drop_cols}")
    df = df.drop(existing_drop_cols, axis=1)
else:
    print("\nno columns to delete")

# STEP 0.2 Feature Engineering (your interaction features)
if set(["energy", "acousticness"]).issubset(df.columns):
    df["energy_acoustic"] = df["energy"] * df["acousticness"]

# STEP 0.3 Rare Category Handling
cat_cols = df.select_dtypes(include=["object"]).columns.tolist()
print(f"\ncategorical columns: {cat_cols}")

processed_cols = []
for col in cat_cols:
    freq = df[col].value_counts(normalize=True)
    rare_vals = freq[freq < 0.01].index
    if len(rare_vals) > 0:
        df[col] = df[col].replace(rare_vals, "Other")
        processed_cols.append(col)
        print(f"  ✓ {col}: replaced {len(rare_vals)} rare values")
    else:
        print(f"  - {col}: no rare values")

print(f"\nprocessed {len(processed_cols)} columns: {processed_cols}")

# STEP 0.4 Split Features and Labels
X = df.drop("target", axis=1)
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# STEP 1: Preprocessing - OneHot for category, Scale numeric features
# SVM strongly depends on standardization, so a scaler is needed
num_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
cat_cols = X.select_dtypes(include=["object"]).columns.tolist()

preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ("num", StandardScaler(), num_cols)
    ]
)

# STEP 2: SVM + Grid Search
svm = SVC(
    kernel="rbf",
    probability=True
)

param_grid = {
    "svm__C": [0.1, 1, 5, 10, 20],
    "svm__gamma": ["scale", 0.01, 0.05, 0.1]
}

pipeline = Pipeline(steps=[
    ("preprocess", preprocessor),
    ("svm", svm)
])

grid = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    scoring="f1",
    cv=5,
    n_jobs=-1,
    verbose=2
)

print("\nrunning SVM GridSearch... ⏳")
grid.fit(X_train, y_train)
print("done! ")

print("\n================ SVM Best Parameters ================")
print(grid.best_params_)
print("Best CV F1 Score:", grid.best_score_)

best_svm = grid.best_estimator_

# STEP 3: Evaluate on TEST SET
y_pred = best_svm.predict(X_test)
y_proba = best_svm.predict_proba(X_test)[:, 1]

cm = confusion_matrix(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
auc = roc_auc_score(y_test, y_proba)

print("\n================ SVM PERFORMANCE (TEST SET) ================\n")
print("Confusion Matrix:")
print(cm)
print(f"\nPrecision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1 Score:  {f1:.4f}")
print(f"ROC AUC:   {auc:.4f}")