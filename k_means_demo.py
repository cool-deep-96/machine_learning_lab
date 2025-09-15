# Import required libraries
import pandas as pd
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

# -------------------------------
# Step 1: Load iris.csv dataset
# -------------------------------
# Make sure your iris.csv file has columns like:
# "sepal_length,sepal_width,petal_length,petal_width,species"
df = pd.read_csv("iris.csv")

print("First 5 rows of the dataset:")
print(df.head())

# Extract only feature columns (ignore species for clustering)
X = df.drop(columns=["species"])

# -------------------------------
# Step 2: Apply K-Means clustering
# -------------------------------
kmeans = KMeans(n_clusters=3, random_state=42)  # Iris has 3 species
kmeans.fit(X)

# Get predicted cluster labels
df['Cluster'] = kmeans.labels_

# -------------------------------
# Step 3: Visualize clusters
# -------------------------------
plt.figure(figsize=(8, 6))

# Using Petal Length vs Petal Width for visualization
plt.scatter(df['petal_length'], df['petal_width'], 
            c=df['Cluster'], cmap='viridis', s=50)

# Plot cluster centers
centers = kmeans.cluster_centers_
plt.scatter(centers[:, 2], centers[:, 3], 
            c='red', s=200, alpha=0.7, marker="X", label="Centroids")

plt.title("K-Means Clustering on Iris Dataset (CSV)")
plt.xlabel("Petal Length (cm)")
plt.ylabel("Petal Width (cm)")
plt.legend()
plt.show()

# -------------------------------
# Step 4: Compare with actual species (optional)
# -------------------------------
print("\nActual species vs KMeans cluster labels:")
print(df[['species', 'Cluster']].head(10))
