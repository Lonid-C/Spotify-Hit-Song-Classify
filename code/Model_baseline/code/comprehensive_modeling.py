"""
Baseline Modeling Script for Spotify Hit Prediction
使用 EDA 中已预处理的 processed_data.csv（已完成 log1p 变换 + z-score 标准化）

Baseline models: Logistic Regression, Decision Tree, Naive Bayes, KNN, 
Perceptron, SVM (Linear), Random Forest, Xgboost
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression, Perceptron
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report, roc_curve
)
import joblib
import warnings
import os
warnings.filterwarnings('ignore')

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# ============== Helper Functions ==============
def evaluate_model(model, X_test, y_test):
    """Evaluate model and return metrics"""
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
    
    return {
        'predictions': y_pred,
        'probabilities': y_pred_proba,
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred),
        'f1': f1_score(y_test, y_pred),
        'roc_auc': roc_auc_score(y_test, y_pred_proba) if y_pred_proba is not None else None
    }

def get_feature_importance(model, feature_names):
    """Extract feature importance from model"""
    if hasattr(model, 'feature_importances_'):
        return pd.DataFrame({
            'feature': feature_names,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)
    elif hasattr(model, 'coef_'):
        return pd.DataFrame({
            'feature': feature_names,
            'coefficient': np.abs(model.coef_[0])
        }).sort_values('coefficient', ascending=False)
    return None

def get_base_models():
    """Define all baseline models"""
    return {
        'Logistic Regression': LogisticRegression(random_state=RANDOM_STATE, max_iter=1000),
        'Decision Tree': DecisionTreeClassifier(max_depth=10, min_samples_split=20, random_state=RANDOM_STATE),
        'Naive Bayes': GaussianNB(),
        'KNN': KNeighborsClassifier(n_neighbors=10),
        'Perceptron': Perceptron(random_state=RANDOM_STATE, max_iter=1000),
        'SVM (Linear)': SVC(kernel='linear', probability=True, random_state=RANDOM_STATE, max_iter=1000),
        'SVM (RBF)': SVC(kernel='rbf', probability=True, random_state=RANDOM_STATE),
        'Random Forest': RandomForestClassifier(n_estimators=100, max_depth=15, random_state=RANDOM_STATE, n_jobs=-1),
        'XGBoost': XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, random_state=RANDOM_STATE, n_jobs=-1, eval_metric='logloss'),
    }

# ============== Main Script ==============
print("="*80)
print("SPOTIFY HIT PREDICTION - BASELINE MODELING")
print("="*80)

# Get script directory for robust path handling
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# [1] 加载 EDA 预处理后的数据（已完成 log1p + z-score 标准化，无需再处理）
print("\n[1/6] Loading preprocessed data from EDA...")
data_path = os.path.join(SCRIPT_DIR, '../../../Data/processed_data/processed_data.csv')
df = pd.read_csv(data_path)
print(f"Data shape: {df.shape}")
print(f"Target distribution:\n{df['target'].value_counts()}")

# [2] 准备特征和目标变量
print("\n[2/6] Preparing features and target...")
# 特征列（与 EDA 保持一致）
discrete_num_cols = ["key", "mode", "time_signature", "sections"]
continuous_num_cols = [
    "danceability", "energy", "loudness", "speechiness", "acousticness", 
    "instrumentalness", "liveness", "valence", "tempo", "duration_ms", "chorus_hit"
]
feature_cols = discrete_num_cols + continuous_num_cols

X = df[feature_cols].copy()
y = df["target"].copy()
print(f"Features: {X.shape[1]} dimensions, Samples: {X.shape[0]}")

# [3] 划分训练集/测试集 (80/20)
print("\n[3/6] Splitting data (80/20 stratified)...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)
print(f"Train: {X_train.shape[0]}, Test: {X_test.shape[0]}")

# [4] 训练所有 Baseline 模型
print("\n[4/6] Training baseline models...")
models = get_base_models()
print(f"Total models: {len(models)}")

results = {}
trained_models = {}

for name, model in models.items():
    print(f"  Training {name}...", end=" ")
    try:
        model.fit(X_train, y_train)
        trained_models[name] = model
        
        eval_results = evaluate_model(model, X_test, y_test)
        results[name] = {k: v for k, v in eval_results.items() 
                        if k not in ['predictions', 'probabilities']}
        
        print(f"✓ Acc: {results[name]['accuracy']:.4f}, F1: {results[name]['f1']:.4f}")
    except Exception as e:
        print(f"✗ Error: {str(e)}")

# [5] 5折交叉验证
print("\n[5/6] 5-fold cross-validation...")
cv_results = {}
for name, model in trained_models.items():
    scores = cross_val_score(model, X_train, y_train, cv=5, scoring='accuracy', n_jobs=-1)
    cv_results[name] = {'mean': scores.mean(), 'std': scores.std()}
    print(f"  {name}: {scores.mean():.4f} (+/- {scores.std():.4f})")

# [6] 汇总结果
print("\n[6/6] Generating results...")
results_df = pd.DataFrame(results).T
results_df['cv_mean'] = [cv_results[name]['mean'] for name in results_df.index]
results_df['cv_std'] = [cv_results[name]['std'] for name in results_df.index]

print("\n" + "="*80)
print("MODEL PERFORMANCE SUMMARY")
print("="*80)
print(results_df.round(4).to_string())
print("="*80)

# Best model analysis
best_model_name = results_df['accuracy'].idxmax()
best_model = trained_models[best_model_name]
print(f"\n🏆 Best Model: {best_model_name}")
print(f"   Accuracy: {results_df.loc[best_model_name, 'accuracy']:.4f}")
print(f"   F1-Score: {results_df.loc[best_model_name, 'f1']:.4f}")
print(f"   CV: {results_df.loc[best_model_name, 'cv_mean']:.4f} (+/- {results_df.loc[best_model_name, 'cv_std']:.4f})")

# Detailed evaluation of best model
y_pred_best = best_model.predict(X_test)
y_pred_proba_best = best_model.predict_proba(X_test)[:, 1] if hasattr(best_model, 'predict_proba') else None

cm = confusion_matrix(y_test, y_pred_best)
print("\nConfusion Matrix:")
print(cm)
print(f"TN: {cm[0,0]}, FP: {cm[0,1]}, FN: {cm[1,0]}, TP: {cm[1,1]}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred_best, target_names=['Non-Hit', 'Hit']))

# Feature importance
feature_importance = get_feature_importance(best_model, X.columns)
if feature_importance is not None:
    print("\n📊 Top 10 Features:")
    print(feature_importance.head(10).to_string(index=False))

# Save models and results
print("\nSaving models and results...")
OUTPUT_DIR = os.path.join(SCRIPT_DIR, '../output')
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Save all models
joblib.dump(best_model, os.path.join(OUTPUT_DIR, 'best_model.pkl'))
for name, model in trained_models.items():
    safe_name = name.replace(' ', '_').replace('(', '').replace(')', '').lower()
    joblib.dump(model, os.path.join(OUTPUT_DIR, f'{safe_name}.pkl'))

# Save results
results_df.to_csv(os.path.join(OUTPUT_DIR, 'model_comparison.csv'))
if feature_importance is not None:
    feature_importance.to_csv(os.path.join(OUTPUT_DIR, 'feature_importance.csv'), index=False)
print(f"✓ Saved {len(trained_models)} models and results to {OUTPUT_DIR}")

# Visualization
print("Generating visualizations...")
sns.set_style('whitegrid')

# Plot 1: CV Results (优化版)
cv_means = [cv_results[name]['mean'] for name in results_df.index]
cv_stds = [cv_results[name]['std'] for name in results_df.index]

# 根据性能排序
sorted_indices = np.argsort(cv_means)
sorted_names = [results_df.index[i] for i in sorted_indices]
sorted_means = [cv_means[i] for i in sorted_indices]
sorted_stds = [cv_stds[i] for i in sorted_indices]

# 使用渐变色（从红到绿）
colors = plt.cm.RdYlGn(np.linspace(0.3, 0.9, len(sorted_means)))

# Plot 1: CV Results
fig1, ax1 = plt.subplots(figsize=(10, 6))
bars = ax1.barh(range(len(sorted_means)), sorted_means, color=colors, alpha=0.85, edgecolor='gray', linewidth=0.5)
ax1.errorbar(sorted_means, range(len(sorted_means)), xerr=sorted_stds, 
             fmt='none', ecolor='black', elinewidth=1.5, capsize=4, capthick=1.5, alpha=0.8)
for i, (mean, std) in enumerate(zip(sorted_means, sorted_stds)):
    ax1.text(mean + 0.01, i, f'{mean:.3f}±{std:.3f}', va='center', fontsize=8, fontweight='bold')
ax1.set_yticks(range(len(sorted_names)))
ax1.set_yticklabels(sorted_names, fontsize=9)
ax1.set_xlabel('CV Accuracy (5-Fold Mean ± Std)', fontsize=10, fontweight='bold')
ax1.set_title('5-Fold Cross-Validation Results', fontweight='bold', fontsize=11)
ax1.set_xlim(0.5, 0.85)
ax1.grid(axis='x', alpha=0.3, linestyle='--')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, '1_cv_results.png'), dpi=300, bbox_inches='tight')
plt.close()

# Plot 2: Confusion Matrix - Best Model (XGBoost)
fig2, ax2 = plt.subplots(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax2,
            xticklabels=['Non-Hit', 'Hit'], yticklabels=['Non-Hit', 'Hit'])
ax2.set_ylabel('True Label')
ax2.set_xlabel('Predicted Label')
ax2.set_title(f'Confusion Matrix - {best_model_name}', fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, '2_confusion_matrix_best.png'), dpi=300, bbox_inches='tight')
plt.close()

# Plot 3: Confusion Matrix - Random Forest
rf_model = trained_models['Random Forest']
y_pred_rf = rf_model.predict(X_test)
cm_rf = confusion_matrix(y_test, y_pred_rf)
fig3, ax3 = plt.subplots(figsize=(6, 5))
sns.heatmap(cm_rf, annot=True, fmt='d', cmap='Greens', ax=ax3,
            xticklabels=['Non-Hit', 'Hit'], yticklabels=['Non-Hit', 'Hit'])
ax3.set_ylabel('True Label')
ax3.set_xlabel('Predicted Label')
ax3.set_title('Confusion Matrix - Random Forest', fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, '3_confusion_matrix_rf.png'), dpi=300, bbox_inches='tight')
plt.close()

# Plot 4: ROC Curves (all models)
fig4, ax4 = plt.subplots(figsize=(8, 6))
for name, model in trained_models.items():
    if hasattr(model, 'predict_proba'):
        y_proba = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        auc = roc_auc_score(y_test, y_proba)
        ax4.plot(fpr, tpr, lw=1.5, label=f'{name} ({auc:.3f})')
ax4.plot([0, 1], [0, 1], 'k--', lw=1, alpha=0.5)
ax4.set_xlabel('False Positive Rate')
ax4.set_ylabel('True Positive Rate')
ax4.set_title('ROC Curves (All Models)', fontweight='bold')
ax4.legend(loc="lower right", fontsize=8)
ax4.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, '4_roc_curves.png'), dpi=300, bbox_inches='tight')
plt.close()

# Plot 5: Feature Importance - XGBoost
if feature_importance is not None:
    fig5, ax5 = plt.subplots(figsize=(8, 6))
    top_features = feature_importance.head(10)
    col_name = 'importance' if 'importance' in top_features.columns else 'coefficient'
    ax5.barh(range(len(top_features)), top_features[col_name], color='mediumpurple')
    ax5.set_yticks(range(len(top_features)))
    ax5.set_yticklabels(top_features['feature'], fontsize=9)
    ax5.set_xlabel('Importance' if col_name == 'importance' else '|Coefficient|')
    ax5.set_title(f'Top 10 Features - {best_model_name}', fontweight='bold')
    ax5.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, '5_feature_importance_best.png'), dpi=300, bbox_inches='tight')
    plt.close()

# Plot 6: Feature Importance - Random Forest
rf_importance = get_feature_importance(rf_model, X.columns)
if rf_importance is not None:
    fig6, ax6 = plt.subplots(figsize=(8, 6))
    top_rf = rf_importance.head(10)
    ax6.barh(range(len(top_rf)), top_rf['importance'], color='forestgreen')
    ax6.set_yticks(range(len(top_rf)))
    ax6.set_yticklabels(top_rf['feature'], fontsize=9)
    ax6.set_xlabel('Importance')
    ax6.set_title('Top 10 Features - Random Forest', fontweight='bold')
    ax6.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, '6_feature_importance_rf.png'), dpi=300, bbox_inches='tight')
    plt.close()

print("✓ Visualizations saved to output/ directory")

# Summary
print("\n" + "="*80)
print("TRAINING COMPLETE!")
print("="*80)
print(f"📊 Total Models: {len(trained_models)}")
print(f"🏆 Best Model: {best_model_name}")
print(f"   Accuracy: {results_df.loc[best_model_name, 'accuracy']:.4f}")
print(f"   F1-Score: {results_df.loc[best_model_name, 'f1']:.4f}")
print(f"   CV Score: {results_df.loc[best_model_name, 'cv_mean']:.4f} (+/- {results_df.loc[best_model_name, 'cv_std']:.4f})")
print(f"💾 Models saved in 'model/' directory")
print(f"📈 Visualizations saved in 'output/' directory")
print("="*80)

