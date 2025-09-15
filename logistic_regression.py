import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.decomposition import PCA

# Load dataset (boston.csv should be present)
df = pd.read_csv("BostonHousing.csv")

# Convert regression target (MEDV) into binary classification
median_value = df["MEDV"].median()
df["HighPrice"] = (df["MEDV"] > median_value).astype(int)

X = df.drop(["MEDV", "HighPrice"], axis=1).values
y = df["HighPrice"].values

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train Logistic Regression
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))

# ---- Visualization with PCA ----
pca = PCA(n_components=2)
X_vis = pca.fit_transform(X)

# Retrain on reduced data for visualization
X_train_vis, X_test_vis, y_train_vis, y_test_vis = train_test_split(
    X_vis, y, test_size=0.2, random_state=42
)

model_vis = LogisticRegression(max_iter=1000)
model_vis.fit(X_train_vis, y_train_vis)

# Plot decision boundary
x_min, x_max = X_vis[:, 0].min() - 1, X_vis[:, 0].max() + 1
y_min, y_max = X_vis[:, 1].min() - 1, X_vis[:, 1].max() + 1
xx, yy = np.meshgrid(np.linspace(x_min, x_max, 200),
                     np.linspace(y_min, y_max, 200))

Z = model_vis.predict(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)

plt.contourf(xx, yy, Z, alpha=0.3, cmap=plt.cm.coolwarm)
plt.scatter(X_vis[:, 0], X_vis[:, 1], c=y, cmap=plt.cm.coolwarm, edgecolor="k")
plt.title("Logistic Regression on Boston Housing (binary classification)")
plt.xlabel("PCA Feature 1")
plt.ylabel("PCA Feature 2")
plt.show()
