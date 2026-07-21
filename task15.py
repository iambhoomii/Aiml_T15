import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# ----------------------------
# Load Dataset
# ----------------------------
wine = load_wine()

df = pd.DataFrame(wine.data, columns=wine.feature_names)

print("Dataset Loaded Successfully!")
print(df.head())

# ----------------------------
# Feature Scaling
# ----------------------------
scaler = StandardScaler()
scaled_data = scaler.fit_transform(df)

# ----------------------------
# Train K-Means
# ----------------------------
k = 3

kmeans = KMeans(
    n_clusters=k,
    random_state=42,
    n_init=10
)

clusters = kmeans.fit_predict(scaled_data)

df["Cluster"] = clusters

# ----------------------------
# Evaluation
# ----------------------------
silhouette = silhouette_score(scaled_data, clusters)
inertia = kmeans.inertia_

print("\nModel Evaluation")
print("---------------------------")
print(f"Silhouette Score : {silhouette:.4f}")
print(f"Inertia          : {inertia:.2f}")

# ----------------------------
# Cluster Profiling
# ----------------------------
print("\nCluster Profiles")
print("---------------------------")

cluster_profile = df.groupby("Cluster").mean()

print(cluster_profile)

# ----------------------------
# Business Names
# ----------------------------
cluster_names = {
    0: "Premium Wines",
    1: "Balanced Wines",
    2: "Strong & Rich Wines"
}

df["Segment"] = df["Cluster"].map(cluster_names)

print("\nSegment Counts")
print(df["Segment"].value_counts())

# ----------------------------
# Stability Check
# ----------------------------
print("\nChecking Stability Across Seeds")

scores = []

for seed in [1,10,20,42,100]:
    model = KMeans(
        n_clusters=3,
        random_state=seed,
        n_init=10
    )

    labels = model.fit_predict(scaled_data)

    score = silhouette_score(scaled_data, labels)

    scores.append(score)

    print(f"Seed {seed}: {score:.4f}")

print("\nAverage Stability Score:", np.mean(scores))

# ----------------------------
# Business Recommendations
# ----------------------------

print("\nRecommended Actions")

recommendations = {
    "Premium Wines":
        "Offer premium membership and luxury promotions.",

    "Balanced Wines":
        "Recommend popular products and bundle offers.",

    "Strong & Rich Wines":
        "Promote specialty collections and exclusive discounts."
}

for segment, action in recommendations.items():
    print(f"\n{segment}")
    print(action)

# ----------------------------
# Visualization
# ----------------------------

plt.figure(figsize=(8,5))

sns.countplot(
    x="Segment",
    data=df
)

plt.title("Cluster Distribution")
plt.xticks(rotation=10)

plt.tight_layout()
plt.show()