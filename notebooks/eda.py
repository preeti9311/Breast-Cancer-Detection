import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import os

os.makedirs('data/eda_plots', exist_ok=True)

df = pd.read_csv('data/breast_cancer.csv')

print("=" * 50)
print("DATASET OVERVIEW")
print("=" * 50)
print(f"Shape     : {df.shape}")
print(f"Features  : {df.shape[1] - 1}")
print(f"Samples   : {df.shape[0]}")
print(f"\nMissing values: {df.isnull().sum().sum()}")
print(f"\nClass Distribution:")
print(f"  Malignant (0): {(df['target']==0).sum()} samples")
print(f"  Benign    (1): {(df['target']==1).sum()} samples")
print("\nFirst 3 rows:")
print(df.head(3).to_string())
print("\nBasic Stats:")
print(df.describe().round(2).to_string())

# ── Plot 1: Class Distribution ─────────────────────────
fig, ax = plt.subplots(figsize=(6, 4))
counts = df['target'].value_counts()
colors = ['#e74c3c', '#27ae60']
bars = ax.bar(['Malignant (0)', 'Benign (1)'], counts.values, color=colors, width=0.5, edgecolor='white')
for bar in bars:
    ax.text(bar.get_x() + bar.get_width()/2,
            bar.get_height() + 3,
            str(int(bar.get_height())),
            ha='center', va='bottom', fontweight='bold', fontsize=12)
ax.set_title('Class Distribution', fontsize=14, pad=12)
ax.set_ylabel('Number of Samples')
ax.set_ylim(0, max(counts.values) + 40)
ax.spines[['top','right']].set_visible(False)
plt.tight_layout()
plt.savefig('data/eda_plots/01_class_distribution.png', dpi=120, bbox_inches='tight')
plt.close()
print("\nPlot 1 saved: class distribution")

# ── Plot 2: Correlation Heatmap ────────────────────────
fig, ax = plt.subplots(figsize=(16, 12))
corr = df.corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, cmap='RdYlGn', center=0,
            annot=False, linewidths=0.3, ax=ax,
            vmin=-1, vmax=1, cbar_kws={'shrink': 0.8})
ax.set_title('Feature Correlation Heatmap', fontsize=14, pad=12)
plt.tight_layout()
plt.savefig('data/eda_plots/02_correlation_heatmap.png', dpi=120, bbox_inches='tight')
plt.close()
print("Plot 2 saved: correlation heatmap")

# ── Plot 3: Top 10 Features — Boxplot by Class ─────────
top_feats = ['mean radius', 'mean texture', 'mean perimeter',
             'mean area', 'mean concavity', 'mean concave points',
             'worst radius', 'worst perimeter', 'worst area', 'worst concavity']

fig, axes = plt.subplots(2, 5, figsize=(20, 8))
axes = axes.flatten()
for i, feat in enumerate(top_feats):
    malignant = df[df['target']==0][feat]
    benign    = df[df['target']==1][feat]
    axes[i].boxplot([malignant, benign],
                    labels=['Malignant', 'Benign'],
                    patch_artist=True,
                    boxprops=dict(facecolor='#fdecea'),
                    medianprops=dict(color='#e74c3c', linewidth=2))
    axes[i].set_title(feat, fontsize=9, fontweight='bold')
    axes[i].tick_params(labelsize=8)
    axes[i].spines[['top','right']].set_visible(False)
plt.suptitle('Top Features: Malignant vs Benign Distribution', fontsize=14, y=1.01)
plt.tight_layout()
plt.savefig('data/eda_plots/03_feature_boxplots.png', dpi=120, bbox_inches='tight')
plt.close()
print("Plot 3 saved: feature boxplots")

# ── Plot 4: Feature Importance (Quick RF) ──────────────
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

X = df.drop('target', axis=1)
y = df['target']
scaler = StandardScaler()
X_sc   = scaler.fit_transform(X)
rf     = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_sc, y)

imp = pd.Series(rf.feature_importances_, index=X.columns)
top10 = imp.sort_values(ascending=True).tail(10)

fig, ax = plt.subplots(figsize=(9, 5))
colors_bar = ['#185FA5' if v >= top10.median() else '#85B7EB' for v in top10.values]
top10.plot(kind='barh', ax=ax, color=colors_bar, edgecolor='white')
ax.set_title('Top 10 Most Important Features (Random Forest)', fontsize=13)
ax.set_xlabel('Importance Score')
ax.spines[['top','right']].set_visible(False)
for i, v in enumerate(top10.values):
    ax.text(v + 0.001, i, f'{v:.3f}', va='center', fontsize=9)
plt.tight_layout()
plt.savefig('data/eda_plots/04_feature_importance.png', dpi=120, bbox_inches='tight')
plt.close()
print("Plot 4 saved: feature importance")

# ── Plot 5: Pairplot — Top 4 features ─────────────────
top4 = ['mean radius', 'mean concavity', 'worst radius', 'worst concavity']
pair_df = df[top4 + ['target']].copy()
pair_df['Diagnosis'] = pair_df['target'].map({0:'Malignant', 1:'Benign'})
g = sns.pairplot(pair_df, hue='Diagnosis',
                 palette={'Malignant':'#e74c3c','Benign':'#27ae60'},
                 plot_kws={'alpha':0.6, 's':30},
                 diag_kind='kde')
g.fig.suptitle('Pairplot — Top 4 Features', y=1.02, fontsize=13)
g.fig.savefig('data/eda_plots/05_pairplot.png', dpi=100, bbox_inches='tight')
plt.close()
print("Plot 5 saved: pairplot")

print("\n" + "=" * 50)
print("ALL 5 PLOTS SAVED in  data/eda_plots/")
print("=" * 50)

print("\nKEY INSIGHTS:")
print(f"  Most important feature : {imp.idxmax()}")
print(f"  Highest corr with target: {abs(df.corr()['target']).drop('target').idxmax()}")
print(f"  Dataset is balanced?    : {'Yes' if abs(counts[0]-counts[1]) < 50 else 'No — slight imbalance'}")
