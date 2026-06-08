import pandas as pd
import matplotlib
matplotlib.use('Agg')

import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv('data/breast_cancer.csv')

print("Shape:", df.shape)
print("\nMissing values:\n", df.isnull().sum().sum())
print("\nTarget counts:\n", df['target'].value_counts())

# Correlation heatmap
plt.figure(figsize=(14,10))
sns.heatmap(df.corr(), cmap='coolwarm', center=0, linewidths=0.5)
plt.title('Feature Correlation Heatmap')
plt.tight_layout()
plt.savefig('data/eda_heatmap.png', dpi=100)

# Class distribution
plt.figure(figsize=(6,4))
df['target'].value_counts().plot(
    kind='bar',
    color=['#e74c3c', '#27ae60']
)

plt.xticks([0,1], ['Malignant', 'Benign'], rotation=0)
plt.title('Class Distribution')
plt.savefig('data/eda_classes.png', dpi=100)

print("\nGraphs saved to data/")