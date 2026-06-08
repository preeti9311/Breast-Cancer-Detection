import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

import matplotlib
matplotlib.use('Agg')

import matplotlib.pyplot as plt

df = pd.read_csv('data/breast_cancer.csv')

X = df.drop('target', axis=1)
y = df['target']

sc = StandardScaler()
X_sc = sc.fit_transform(X)

rf = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf.fit(X_sc, y)

imp = pd.Series(
    rf.feature_importances_,
    index=X.columns
).sort_values(ascending=True)

imp.tail(10).plot(
    kind='barh',
    figsize=(8,5),
    color='#378ADD'
)

plt.title('Top 10 Important Features')
plt.tight_layout()
plt.savefig('data/top_features.png', dpi=100)

print("Top 5 features:")
print(imp.tail(5))