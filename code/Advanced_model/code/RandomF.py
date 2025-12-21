
# Random Forest Optimization Pipeline: Train/Test Evaluation Version

import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

# STEP 0: Load Data
df = pd.read_csv("../../../Data/processed_data/processed_data.csv")  # 修改为你的路径

# STEP 0.1 delete unnecessary columns
drop_cols = ["track", "uri"]
existing_drop_cols = [c for c in drop_cols if c in df.columns]

if existing_drop_cols:
    print(f"\n将从数据集中删除以下列（不参与训练）: {existing_drop_cols}")
    df = df.drop(existing_drop_cols, axis=1)
else:
    print("\n无需删除列（track 或 uri 不在数据中）")

# STEP 0.2 Feature Engineering

if set(["energy", "acousticness"]).issubset(df.columns):
    df["energy_acoustic"] = df["energy"] * df["acousticness"]

# STEP 0.3 Rare Category Handling
cat_cols = df.select_dtypes(include=["object"]).columns.tolist()
print(f"\n找到的类别列: {cat_cols}")
print(f"类别列数量: {len(cat_cols)}")

processed_cols = []
for col in cat_cols:
    freq = df[col].value_counts(normalize=True)
    rare_vals = freq[freq < 0.01].index
    if len(rare_vals) > 0:
        df[col] = df[col].replace(rare_vals, "Other")
        processed_cols.append(col)
        print(f"  ✓ {col}: 处理了 {len(rare_vals)} 个稀有值")
    else:
        print(f"  - {col}: 无需处理（无稀有值）")

print(f"\n实际处理了 {len(processed_cols)} 列: {processed_cols}")

# STEP 0.4 Split Features and Labels
X = df.drop("target", axis=1)
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# STEP 1: Preprocessing (One-Hot)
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

# STEP 2: Random Forest + Grid Search
rf = RandomForestClassifier(
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)

param_grid = {
    "rf__n_estimators": [300, 500],
    "rf__max_depth": [10, 20],
    "rf__min_samples_split": [2, 5, 10],
    "rf__min_samples_leaf": [1, 2, 4],
    "rf__max_features": ["sqrt", "log2"],
}

pipeline = Pipeline(steps=[
    ("preprocess", preprocessor),
    ("rf", rf)
])

grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    scoring="f1",
    cv=5,
    n_jobs=-1,
    verbose=2
)

print("\nRunning GridSearch... ⏳")
grid_search.fit(X_train, y_train)
print("Done! 🎉")

print("\n================ Best Model Info ================\n")
print("Best Parameters:", grid_search.best_params_)
print("Best CV F1 Score:", grid_search.best_score_)

best_model = grid_search.best_estimator_
 
# STEP 3: Evaluate on TEST SET
y_pred = best_model.predict(X_test)
y_proba = best_model.predict_proba(X_test)[:, 1]

cm = confusion_matrix(y_test, y_pred)
print("\n================ CONFUSION MATRIX (Test Set) ================\n")
print(cm)

precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
auc = roc_auc_score(y_test, y_proba)

print("\n================ FINAL PERFORMANCE on TEST SET ================\n")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1 Score:  {f1:.4f}")
print(f"ROC AUC:   {auc:.4f}")

# STEP 4: Print Top-15 Feature Importances
print("\n================ TOP 15 IMPORTANT FEATURES ================\n")

# 1. get random forest model
rf_model = best_model.named_steps["rf"]

# 2. get OneHot features
ohe = best_model.named_steps["preprocess"].named_transformers_["cat"].named_steps["onehot"]
ohe_features = ohe.get_feature_names_out(input_features=cat_cols)

# 3. get numerical features
all_num_features = [col for col in X.columns if col not in cat_cols]

# 4. merge features
feature_names = list(ohe_features) + all_num_features

# 5. get feature importance
importances = rf_model.feature_importances_

# 6. sort and print top 15 features
importance_df = pd.DataFrame({
    "feature": feature_names,
    "importance": importances
}).sort_values("importance", ascending=False)

print(importance_df.head(15))