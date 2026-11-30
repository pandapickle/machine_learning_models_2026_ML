# Assignment K-Means Q2: Student Clustering with K-Means vs Hierarchical + PCA
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, davies_bouldin_score

np.random.seed(42)

n = 120
df = pd.DataFrame({
    "MidSemMarks": np.random.randint(30, 95, n).astype(float),
    "EndSemMarks": np.random.randint(30, 100, n).astype(float),
    "Attendance(%)": np.random.randint(50, 100, n).astype(float),
    "StudyHrs/Day": np.random.randint(1, 10, n).astype(float),
    "MissedAssign": np.random.randint(0, 10, n).astype(float),
})

sample = pd.DataFrame({
    "MidSemMarks": [71, 81, 60, 44, 46, 41, 53, 85, 80, 45],
    "EndSemMarks": [40, 57, 88, 76, 94, 94, 99, 65, 52, 59],
    "Attendance(%)": [92, 76, 64, 99, 68, 93, 53, 76, 99, 71],
    "StudyHrs/Day": [2, 2, 5, 2, 7, 1, 8, 2, 5, 1],
    "MissedAssign": [7, 4, 0, 6, 1, 3, 6, 9, 5, 6],
}).astype(float)

df.iloc[0:10] = sample.values

print("Shape:", df.shape)
print("\nMissing values:\n", df.isnull().sum())
print("Duplicate records:", df.duplicated().sum())
df = df.drop_duplicates().reset_index(drop=True)

features = ["MidSemMarks", "EndSemMarks", "Attendance(%)", "StudyHrs/Day", "MissedAssign"]
X = df[features]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

K_range = range(2, 9)
results = {"random": {"wcss": [], "iters": [], "sil": []},
           "k-means++": {"wcss": [], "iters": [], "sil": []}}

for init in ["random", "k-means++"]:
    for k in K_range:
        km = KMeans(n_clusters=k, init=init, random_state=42, n_init=10)
        labels = km.fit_predict(X_scaled)
        results[init]["wcss"].append(km.inertia_)
        results[init]["iters"].append(km.n_iter_)
        results[init]["sil"].append(silhouette_score(X_scaled, labels))

comparison = pd.DataFrame({
    "K": list(K_range),
    "WCSS_random": results["random"]["wcss"],
    "WCSS_kpp": results["k-means++"]["wcss"],
    "Iter_random": results["random"]["iters"],
    "Iter_kpp": results["k-means++"]["iters"],
    "Sil_random": results["random"]["sil"],
    "Sil_kpp": results["k-means++"]["sil"],
})
print("\nComparison of initialization methods:")
print(comparison.round(4).to_string(index=False))

best_init = "k-means++" if np.mean(results["k-means++"]["sil"]) >= np.mean(results["random"]["sil"]) else "random"
print(f"\nBetter initialization overall: {best_init}")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].plot(list(K_range), results[best_init]["wcss"], marker="o", color="steelblue", linewidth=2)
axes[0].set_title(f"Elbow Curve ({best_init})", fontweight="bold")
axes[0].set_xlabel("K")
axes[0].set_ylabel("WCSS")
axes[0].grid(alpha=0.3)

axes[1].plot(list(K_range), results[best_init]["sil"], marker="s", color="darkorange", linewidth=2)
axes[1].set_title(f"Silhouette Score ({best_init})", fontweight="bold")
axes[1].set_xlabel("K")
axes[1].set_ylabel("Silhouette Score")
axes[1].grid(alpha=0.3)
plt.tight_layout()
plt.show()

optimal_k = list(K_range)[int(np.argmax(results[best_init]["sil"]))]
print(f"\nOptimal K: {optimal_k}")

final_km = KMeans(n_clusters=optimal_k, init=best_init, random_state=42, n_init=10)
df["Cluster"] = final_km.fit_predict(X_scaled)

pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_scaled)
centroids_pca = pca.transform(final_km.cluster_centers_)

plt.figure(figsize=(9, 7))
colors = plt.cm.tab10(np.linspace(0, 1, optimal_k))
for c in range(optimal_k):
    mask = df["Cluster"] == c
    plt.scatter(X_pca[mask, 0], X_pca[mask, 1], s=70, color=colors[c],
                label=f"Cluster {c}", alpha=0.75, edgecolors="k")
plt.scatter(centroids_pca[:, 0], centroids_pca[:, 1], s=350, c="black",
            marker="X", edgecolors="yellow", linewidths=2, label="Centroids")
plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% var)")
plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% var)")
plt.title(f"K-Means Clusters in 2D PCA Space (K={optimal_k})", fontweight="bold")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

db_index = davies_bouldin_score(X_scaled, df["Cluster"])
print(f"\nDavies-Bouldin Index (final model): {db_index:.4f}")

cluster_means = df.groupby("Cluster")[features].mean().round(2)
print("\nMean feature values per cluster:")
print(cluster_means)

def label_cluster(row, overall):
    if row["EndSemMarks"] >= overall["EndSemMarks"] and row["MissedAssign"] <= overall["MissedAssign"]:
        return "High Performers"
    if row["EndSemMarks"] < overall["EndSemMarks"] and row["MissedAssign"] > overall["MissedAssign"]:
        return "At-Risk"
    return "Average"

overall_mean = df[features].mean()
labels_map = {c: label_cluster(cluster_means.loc[c], overall_mean) for c in cluster_means.index}
print("\nCluster interpretations:")
for c, lab in labels_map.items():
    print(f"  Cluster {c}: {lab}")

agg = AgglomerativeClustering(n_clusters=optimal_k)
agg_labels = agg.fit_predict(X_scaled)
km_sil = silhouette_score(X_scaled, df["Cluster"])
agg_sil = silhouette_score(X_scaled, agg_labels)
print(f"\nSilhouette - K-Means: {km_sil:.4f}")
print(f"Silhouette - Agglomerative: {agg_sil:.4f}")

new_students = pd.DataFrame({
    "MidSemMarks": [78, 42, 65, 88, 50],
    "EndSemMarks": [82, 45, 70, 91, 55],
    "Attendance(%)": [90, 60, 75, 95, 65],
    "StudyHrs/Day": [6, 2, 4, 7, 3],
    "MissedAssign": [1, 8, 4, 0, 7],
})
new_scaled = scaler.transform(new_students[features])
new_students["PredictedCluster"] = final_km.predict(new_scaled)
new_students["Category"] = new_students["PredictedCluster"].map(labels_map)
print("\nPredictions for new students:")
print(new_students)
