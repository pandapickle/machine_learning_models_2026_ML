# Assignment K-Means Q1: Customer Segmentation using K-Means (Elbow + Silhouette)
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

np.random.seed(42)

n = 120
data = {
    "Age": np.random.randint(18, 70, n).astype(float),
    "AnnualIncome(k)": np.random.randint(15, 140, n).astype(float),
    "SpendingScore": np.random.randint(1, 100, n).astype(float),
    "Visits/Month": np.random.randint(1, 30, n).astype(float),
    "AvgBill": np.random.randint(200, 5000, n).astype(float),
}
df = pd.DataFrame(data)

sample = pd.DataFrame({
    "Age": [46, 46, 69, 24, 52, 56, 57, 20, 67, 30],
    "AnnualIncome(k)": [125, 80, 80, 72, 118, 140, 16, 39, 74, 81],
    "SpendingScore": [72, 76, 61, 39, 89, 51, 68, 31, 42, 30],
    "Visits/Month": [24, 6, 20, 4, 20, 14, 2, 19, 14, 20],
    "AvgBill": [3914, 1612, 1625, 842, 443, 1390, 587, 346, 4941, 2509],
}).astype(float)

df.iloc[0:10] = sample.values

print("Shape:", df.shape)
print("\nMissing values:\n", df.isnull().sum())
print("Duplicate records:", df.duplicated().sum())

df = df.drop_duplicates().reset_index(drop=True)

features = ["Age", "AnnualIncome(k)", "SpendingScore", "Visits/Month", "AvgBill"]
X = df[features]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

wcss = []
sil_scores = []
K_range = range(2, 11)

for k in K_range:
    km = KMeans(n_clusters=k, init="k-means++", random_state=42, n_init=10)
    labels = km.fit_predict(X_scaled)
    wcss.append(km.inertia_)
    sil_scores.append(silhouette_score(X_scaled, labels))

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].plot(list(K_range), wcss, marker="o", color="steelblue", linewidth=2)
axes[0].set_title("Elbow Curve (WCSS vs K)", fontweight="bold")
axes[0].set_xlabel("Number of Clusters (K)")
axes[0].set_ylabel("WCSS")
axes[0].grid(alpha=0.3)

axes[1].plot(list(K_range), sil_scores, marker="s", color="darkorange", linewidth=2)
axes[1].set_title("Silhouette Score vs K", fontweight="bold")
axes[1].set_xlabel("Number of Clusters (K)")
axes[1].set_ylabel("Silhouette Score")
axes[1].grid(alpha=0.3)
plt.tight_layout()
plt.show()

optimal_k = list(K_range)[int(np.argmax(sil_scores))]
print(f"\nOptimal K (highest silhouette): {optimal_k}")
print("Silhouette scores per K:")
for k, s in zip(K_range, sil_scores):
    print(f"  K={k}: {s:.4f}")

final_km = KMeans(n_clusters=optimal_k, init="k-means++", random_state=42, n_init=10)
df["Cluster"] = final_km.fit_predict(X_scaled)

centroids_original = scaler.inverse_transform(final_km.cluster_centers_)
centroid_df = pd.DataFrame(centroids_original, columns=features)
centroid_df.index.name = "Cluster"
print("\nCluster centroids (original scale):")
print(centroid_df.round(2))

print("\nCustomers per cluster:")
print(df["Cluster"].value_counts().sort_index())

plt.figure(figsize=(9, 7))
colors = plt.cm.tab10(np.linspace(0, 1, optimal_k))
for c in range(optimal_k):
    subset = df[df["Cluster"] == c]
    plt.scatter(subset["AnnualIncome(k)"], subset["SpendingScore"],
                s=70, color=colors[c], label=f"Cluster {c}", alpha=0.75, edgecolors="k")

plt.scatter(centroid_df["AnnualIncome(k)"], centroid_df["SpendingScore"],
            s=350, c="black", marker="X", edgecolors="yellow", linewidths=2, label="Centroids")
plt.xlabel("Annual Income (k)")
plt.ylabel("Spending Score")
plt.title("Customer Segments: Annual Income vs Spending Score", fontweight="bold")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

names = {}
for c in range(optimal_k):
    row = centroid_df.loc[c]
    inc = "High Income" if row["AnnualIncome(k)"] > centroid_df["AnnualIncome(k)"].mean() else "Low Income"
    spd = "High Spender" if row["SpendingScore"] > centroid_df["SpendingScore"].mean() else "Low Spender"
    names[c] = f"{inc} - {spd}"

df["Segment"] = df["Cluster"].map(names)
print("\nCluster interpretations:")
for c in range(optimal_k):
    print(f"  Cluster {c}: {names[c]}  ({df[df['Cluster']==c].shape[0]} customers)")

new_customers = pd.DataFrame({
    "Age": [25, 45, 60, 35, 50],
    "AnnualIncome(k)": [30, 90, 130, 60, 110],
    "SpendingScore": [85, 45, 20, 70, 55],
    "Visits/Month": [22, 10, 3, 18, 12],
    "AvgBill": [1200, 2500, 4000, 1800, 3200],
})

new_scaled = scaler.transform(new_customers[features])
new_customers["PredictedCluster"] = final_km.predict(new_scaled)
new_customers["Segment"] = new_customers["PredictedCluster"].map(names)
print("\nPredictions for new customers:")
print(new_customers)
