import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
import skfuzzy as fuzz

# Load dataset
df = pd.read_csv("iris.csv")

# Drop label column if exists
if "species" in df.columns:
    X = df.drop("species", axis=1).values
    y = df["species"]
else:
    X = df.values
    y = None

# Reduce dimensions for plotting
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X)

# Transpose for scikit-fuzzy (it expects features x samples)
data = X.T

# Apply Fuzzy C-Means
n_clusters = 3
cntr, u, u0, d, jm, p, fpc = fuzz.cluster.cmeans(
    data, c=n_clusters, m=2, error=0.005, maxiter=1000, init=None
)

# Hard clustering: max membership for each sample
cluster_membership = np.argmax(u, axis=0)

# Plot results
plt.figure(figsize=(8,6))
plt.scatter(
    X_pca[:,0], X_pca[:,1],
    c=cluster_membership, cmap="viridis", s=50, alpha=0.7
)
# Project fuzzy centers into PCA space for visualization
cntr_pca = pca.transform(cntr)
plt.scatter(
    cntr_pca[:,0], cntr_pca[:,1],
    marker="X", s=200, c="red", label="Cluster Centers"
)
plt.title("Fuzzy C-Means Clustering on Iris Dataset (PCA Reduced)")
plt.xlabel("PCA Component 1")
plt.ylabel("PCA Component 2")
plt.legend()
plt.show()

# Print FPC (Fuzzy Partition Coefficient)
print("Fuzzy Partition Coefficient (FPC):", fpc)
