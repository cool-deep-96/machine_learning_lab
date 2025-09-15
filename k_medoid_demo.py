import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from sklearn.decomposition import PCA
from pyclustering.cluster.kmedoids import kmedoids
from pyclustering.utils import distance_metric, type_metric
import numpy as np

# Load dataset
df = pd.read_csv("iris.csv")

# Drop label column if exists
if "species" in df.columns:
    X = df.drop("species", axis=1).values
    y = df["species"]
else:
    X = df.values
    y = None

# Encode labels (optional, for coloring reference)
if y is not None:
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
else:
    y_encoded = None

# --- K-Medoids with pyclustering ---
# Initialize medoid indices randomly (pick 3 points)
np.random.seed(42)
initial_medoids = np.random.choice(len(X), 3, replace=False).tolist()

# Euclidean distance
metric = distance_metric(type_metric.EUCLIDEAN)

# Run K-Medoids
kmedoids_instance = kmedoids(X, initial_medoids, metric=metric)
kmedoids_instance.process()

clusters = kmedoids_instance.get_clusters()
medoids = kmedoids_instance.get_medoids()

# Convert cluster list to label array
cluster_labels = np.zeros(len(X))
for cluster_id, cluster in enumerate(clusters):
    for index in cluster:
        cluster_labels[index] = cluster_id

# --- PCA for 2D visualization ---
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X)

# Plot results
plt.figure(figsize=(8, 6))
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=cluster_labels, cmap="viridis", s=50, alpha=0.7)

# Plot medoids
plt.scatter(
    X_pca[medoids, 0],
    X_pca[medoids, 1],
    c="red",
    marker="X",
    s=200,
    label="Medoids"
)

plt.title("K-Medoids Clustering on Iris Dataset (PCA Reduced)")
plt.xlabel("PCA Component 1")
plt.ylabel("PCA Component 2")
plt.legend()
plt.show()
