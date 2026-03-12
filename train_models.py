"""
Heart Disease Risk Factor Analysis - Model Training Script
Trains all 7 ML models and saves results.
"""
import pandas as pd
import numpy as np
import json
import pickle
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, roc_auc_score, confusion_matrix,
                              classification_report)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB

# Try XGBoost, fall back to GradientBoostingClassifier
try:
    from xgboost import XGBClassifier
    USE_XGBOOST = True
    print("Using XGBoost")
except ImportError:
    USE_XGBOOST = False
    print("XGBoost not available, using sklearn GradientBoostingClassifier (equivalent)")

# ── Load Data ──────────────────────────────────────────────────────────────
df = pd.read_csv('data/heart.csv')
print(f"\nDataset shape: {df.shape}")
print(f"Target distribution:\n{df['target'].value_counts()}\n")

X = df.drop('target', axis=1)
y = df['target']

feature_names = list(X.columns)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

# ── Define Models ──────────────────────────────────────────────────────────
if USE_XGBOOST:
    gb_model = XGBClassifier(n_estimators=100, learning_rate=0.1, max_depth=4,
                              use_label_encoder=False, eval_metric='logloss', random_state=42)
    gb_name  = "XGBoost"
else:
    gb_model = GradientBoostingClassifier(n_estimators=100, learning_rate=0.1,
                                           max_depth=4, random_state=42)
    gb_name  = "Gradient Boosting"

models = {
    "Logistic Regression":  (LogisticRegression(max_iter=1000, random_state=42), True),
    "Decision Tree":        (DecisionTreeClassifier(max_depth=5, random_state=42), False),
    "Random Forest":        (RandomForestClassifier(n_estimators=100, random_state=42), False),
    "SVM":                  (SVC(probability=True, kernel='rbf', random_state=42), True),
    "KNN":                  (KNeighborsClassifier(n_neighbors=5), True),
    "Naïve Bayes":          (GaussianNB(), False),
    gb_name:                (gb_model, False),
}

results = {}
feature_importances = {}

print("=" * 60)
print(f"{'Model':<22} {'Acc':>6} {'Prec':>6} {'Rec':>6} {'F1':>6} {'AUC':>6}")
print("=" * 60)

for name, (model, needs_scale) in models.items():
    Xtr = X_train_sc if needs_scale else X_train.values
    Xte = X_test_sc  if needs_scale else X_test.values

    model.fit(Xtr, y_train)
    y_pred = model.predict(Xte)
    y_prob = model.predict_proba(Xte)[:, 1]

    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec  = recall_score(y_test, y_pred, zero_division=0)
    f1   = f1_score(y_test, y_pred, zero_division=0)
    auc  = roc_auc_score(y_test, y_prob)
    cm   = confusion_matrix(y_test, y_pred).tolist()

    results[name] = {
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "roc_auc": round(auc, 4),
        "confusion_matrix": cm
    }

    # Feature importances
    if hasattr(model, 'feature_importances_'):
        fi = dict(zip(feature_names, model.feature_importances_.tolist()))
        feature_importances[name] = fi
    elif hasattr(model, 'coef_'):
        fi = dict(zip(feature_names, np.abs(model.coef_[0]).tolist()))
        feature_importances[name] = fi

    print(f"{name:<22} {acc:>6.3f} {prec:>6.3f} {rec:>6.3f} {f1:>6.3f} {auc:>6.3f}")

print("=" * 60)

# ── Save artifacts ──────────────────────────────────────────────────────────
with open('models/results.json', 'w') as f:
    json.dump(results, f, indent=2)

with open('models/feature_importances.json', 'w') as f:
    json.dump(feature_importances, f, indent=2)

with open('models/scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

# Save best model
best_model_name = max(results, key=lambda k: results[k]['roc_auc'])
best_model = models[best_model_name][0]
needs_scale = models[best_model_name][1]
with open('models/best_model.pkl', 'wb') as f:
    pickle.dump({'model': best_model, 'name': best_model_name,
                 'needs_scale': needs_scale, 'features': feature_names}, f)

print(f"\n✅ Best model: {best_model_name} (AUC: {results[best_model_name]['roc_auc']:.4f})")
print("✅ All artifacts saved in models/")
