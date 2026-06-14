import pandas as pd
import numpy as np
import joblib
import json
import warnings
warnings.filterwarnings('ignore')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, roc_auc_score,
                             classification_report, confusion_matrix,
                             roc_curve, precision_recall_curve)
from xgboost import XGBClassifier

print("=" * 55)
print("  DAY 3 — ML MODEL TRAINING")
print("=" * 55)

# ── Load Data ──────────────────────────────────────────
df     = pd.read_csv('data/breast_cancer.csv')
X      = df.drop('target', axis=1)
y      = df['target']
feats  = list(X.columns)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

scaler   = StandardScaler()
X_tr_sc  = scaler.fit_transform(X_train)
X_te_sc  = scaler.transform(X_test)

print(f"\nTraining samples : {len(X_train)}")
print(f"Testing  samples : {len(X_test)}")
print(f"Features         : {len(feats)}")

# ── Define Models ──────────────────────────────────────
models = {
    "Random Forest": RandomForestClassifier(
        n_estimators=200, max_depth=10,
        min_samples_split=5, random_state=42, n_jobs=-1),
    "XGBoost": XGBClassifier(
        n_estimators=200, max_depth=5, learning_rate=0.05,
        use_label_encoder=False, eval_metric='logloss',
        random_state=42, verbosity=0),
    "Logistic Regression": LogisticRegression(
        max_iter=2000, C=1.0, random_state=42),
    "SVM": SVC(
        kernel='rbf', C=10, gamma='scale',
        probability=True, random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=150, max_depth=4,
        learning_rate=0.1, random_state=42),
}

# ── Train & Evaluate All Models ────────────────────────
print("\n" + "-" * 55)
print(f"{'Model':<22} {'Acc':>6} {'AUC':>6} {'CV(5)':>7} {'Prec':>6} {'Rec':>6}")
print("-" * 55)

results    = {}
cv_obj     = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
best_acc   = 0
best_name  = ""
best_model = None

for name, model in models.items():
    model.fit(X_tr_sc, y_train)
    preds    = model.predict(X_te_sc)
    proba    = model.predict_proba(X_te_sc)[:, 1]
    acc      = accuracy_score(y_test, preds)
    auc      = roc_auc_score(y_test, proba)
    cv_score = cross_val_score(model, X_tr_sc, y_train,
                               cv=cv_obj, scoring='accuracy').mean()
    report   = classification_report(y_test, preds, output_dict=True)
    prec     = report['weighted avg']['precision']
    rec      = report['weighted avg']['recall']

    results[name] = {
        "accuracy"  : round(acc  * 100, 2),
        "auc"       : round(auc,         4),
        "cv_score"  : round(cv_score * 100, 2),
        "precision" : round(prec * 100, 2),
        "recall"    : round(rec  * 100, 2),
    }
    print(f"{name:<22} {acc*100:>5.1f}% {auc:>6.4f} {cv_score*100:>6.1f}% {prec*100:>5.1f}% {rec*100:>5.1f}%")

    if acc > best_acc:
        best_acc   = acc
        best_name  = name
        best_model = model

print("-" * 55)
print(f"\nBest Model : {best_name}")
print(f"Accuracy   : {best_acc * 100:.2f}%")

# ── Save Best Model ────────────────────────────────────
joblib.dump(best_model, 'models/best_model.pkl')
joblib.dump(scaler,     'models/scaler.pkl')
joblib.dump(feats,      'models/features.pkl')

with open('models/results.json', 'w') as f:
    json.dump({
        "best_model": best_name,
        "best_accuracy": round(best_acc * 100, 2),
        "all_results": results
    }, f, indent=2)

print("\nModels saved to /models/")

# ── Plot 1: Model Comparison Bar Chart ────────────────
names  = list(results.keys())
accs   = [v['accuracy']  for v in results.values()]
aucs   = [v['auc'] * 100 for v in results.values()]
cvs    = [v['cv_score']  for v in results.values()]

x   = np.arange(len(names))
w   = 0.25
fig, ax = plt.subplots(figsize=(13, 6))
b1  = ax.bar(x - w, accs, w, label='Test Accuracy %',  color='#378ADD', alpha=0.88)
b2  = ax.bar(x,     aucs, w, label='AUC %',            color='#1D9E75', alpha=0.88)
b3  = ax.bar(x + w, cvs,  w, label='CV Score %',       color='#EF9F27', alpha=0.88)

for bars in [b1, b2, b3]:
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.1,
                f'{bar.get_height():.1f}',
                ha='center', va='bottom', fontsize=7.5)

ax.set_xticks(x)
ax.set_xticklabels(names, rotation=12, ha='right', fontsize=10)
ax.set_ylim(85, 102)
ax.set_ylabel('Score (%)')
ax.set_title('Model Comparison — Accuracy, AUC, CV Score', fontsize=13)
ax.legend(fontsize=10)
ax.spines[['top', 'right']].set_visible(False)
ax.grid(axis='y', alpha=0.25)
plt.tight_layout()
plt.savefig('models/plot_model_comparison.png', dpi=120, bbox_inches='tight')
plt.close()
print("Plot 1 saved: model_comparison")

# ── Plot 2: Confusion Matrix (Best Model) ─────────────
best_preds = best_model.predict(X_te_sc)
cm         = confusion_matrix(y_test, best_preds)

fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
            xticklabels=['Malignant', 'Benign'],
            yticklabels=['Malignant', 'Benign'],
            linewidths=1, linecolor='white',
            annot_kws={"size": 16, "weight": "bold"})
ax.set_xlabel('Predicted Label', fontsize=11)
ax.set_ylabel('True Label',      fontsize=11)
ax.set_title(f'Confusion Matrix — {best_name}', fontsize=12)
plt.tight_layout()
plt.savefig('models/plot_confusion_matrix.png', dpi=120, bbox_inches='tight')
plt.close()
print("Plot 2 saved: confusion_matrix")

# ── Plot 3: ROC Curves (All Models) ───────────────────
fig, ax = plt.subplots(figsize=(8, 6))
colors_roc = ['#378ADD', '#1D9E75', '#EF9F27', '#D85A30', '#7F77DD']

for (name, model), color in zip(models.items(), colors_roc):
    proba    = model.predict_proba(X_te_sc)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, proba)
    auc_val  = roc_auc_score(y_test, proba)
    ax.plot(fpr, tpr, label=f'{name} (AUC={auc_val:.3f})',
            color=color, linewidth=2)

ax.plot([0, 1], [0, 1], 'k--', linewidth=1, alpha=0.5, label='Random')
ax.set_xlabel('False Positive Rate', fontsize=11)
ax.set_ylabel('True Positive Rate',  fontsize=11)
ax.set_title('ROC Curves — All Models', fontsize=13)
ax.legend(fontsize=9, loc='lower right')
ax.spines[['top', 'right']].set_visible(False)
ax.grid(alpha=0.2)
plt.tight_layout()
plt.savefig('models/plot_roc_curves.png', dpi=120, bbox_inches='tight')
plt.close()
print("Plot 3 saved: roc_curves")

# ── Plot 4: Precision-Recall Curve (Best Model) ───────
proba_best = best_model.predict_proba(X_te_sc)[:, 1]
prec_arr, rec_arr, _ = precision_recall_curve(y_test, proba_best)

fig, ax = plt.subplots(figsize=(7, 5))
ax.plot(rec_arr, prec_arr, color='#378ADD', linewidth=2.5)
ax.fill_between(rec_arr, prec_arr, alpha=0.08, color='#378ADD')
ax.set_xlabel('Recall',    fontsize=11)
ax.set_ylabel('Precision', fontsize=11)
ax.set_title(f'Precision-Recall Curve — {best_name}', fontsize=12)
ax.spines[['top', 'right']].set_visible(False)
ax.grid(alpha=0.2)
plt.tight_layout()
plt.savefig('models/plot_precision_recall.png', dpi=120, bbox_inches='tight')
plt.close()
print("Plot 4 saved: precision_recall")

# ── Final Report Print ─────────────────────────────────
print("\n" + "=" * 55)
print("  CLASSIFICATION REPORT — " + best_name)
print("=" * 55)
print(classification_report(y_test, best_preds,
      target_names=['Malignant', 'Benign']))

print("=" * 55)
print("  DAY 3 COMPLETE!")
print(f"  Best model   : {best_name}")
print(f"  Accuracy     : {best_acc * 100:.2f}%")
print("  Files saved  : models/best_model.pkl")
print("                 models/scaler.pkl")
print("                 models/features.pkl")
print("                 models/results.json")
print("                 models/plot_*.png (4 plots)")
print("=" * 55)
