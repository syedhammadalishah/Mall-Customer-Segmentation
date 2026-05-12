"""
Lab 11: Unsupervised Learning using K-Means Clustering
Mall Customer Segmentation - Complete Analysis Script
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# STEP 1: Load Dataset
# ─────────────────────────────────────────────
data = pd.read_csv("Mall_Customers.csv")

print("=" * 50)
print("DATASET OVERVIEW")
print("=" * 50)
print(f"\nShape: {data.shape}")
print(f"\nColumns:\n{list(data.columns)}")
print(f"\nFirst 5 rows:\n{data.head()}")
print(f"\nData Info:")
data.info()
print(f"\nNull Values:\n{data.isnull().sum()}")
print(f"\nBasic Statistics:\n{data.describe()}")

# ─────────────────────────────────────────────
# STEP 2: Select Features
# ─────────────────────────────────────────────
X = data[['Annual Income (k$)', 'Spending Score (1-100)']]

# ─────────────────────────────────────────────
# STEP 3: Visualize Raw Customer Data
# ─────────────────────────────────────────────
plt.figure(figsize=(9, 6))
plt.scatter(X['Annual Income (k$)'], X['Spending Score (1-100)'],
            color='steelblue', edgecolors='white', s=80, alpha=0.8)
plt.xlabel("Annual Income (k$)", fontsize=13)
plt.ylabel("Spending Score (1-100)", fontsize=13)
plt.title("Customer Distribution (Before Clustering)", fontsize=15, fontweight='bold')
plt.grid(True, linestyle='--', alpha=0.4)
plt.tight_layout()
plt.savefig("01_customer_distribution.png", dpi=150)
plt.show()
print("\n✅ Saved: 01_customer_distribution.png")

# ─────────────────────────────────────────────
# STEP 4: Elbow Method — Find Optimal K
# ─────────────────────────────────────────────
wcss = []
K_range = range(1, 11)

for i in K_range:
    kmeans = KMeans(n_clusters=i, init='k-means++', random_state=42, n_init=10)
    kmeans.fit(X)
    wcss.append(kmeans.inertia_)

plt.figure(figsize=(9, 6))
plt.plot(K_range, wcss, marker='o', color='crimson', linewidth=2,
         markersize=8, markerfacecolor='white', markeredgewidth=2)
plt.axvline(x=5, color='green', linestyle='--', alpha=0.7, label='Optimal K=5')
plt.fill_between(K_range, wcss, alpha=0.1, color='crimson')
plt.xlabel("Number of Clusters (K)", fontsize=13)
plt.ylabel("WCSS (Within-Cluster Sum of Squares)", fontsize=13)
plt.title("Elbow Method — Finding Optimal K", fontsize=15, fontweight='bold')
plt.legend(fontsize=12)
plt.xticks(K_range)
plt.grid(True, linestyle='--', alpha=0.4)
plt.tight_layout()
plt.savefig("02_elbow_method.png", dpi=150)
plt.show()
print("✅ Saved: 02_elbow_method.png")

# Print WCSS values
print("\nWCSS Values:")
for k, w in zip(K_range, wcss):
    print(f"  K={k}: {w:.2f}")

# ─────────────────────────────────────────────
# STEP 5: Apply K-Means with K=5
# ─────────────────────────────────────────────
K_OPTIMAL = 5
kmeans = KMeans(n_clusters=K_OPTIMAL, init='k-means++', random_state=42, n_init=10)
y_kmeans = kmeans.fit_predict(X)
data['Cluster'] = y_kmeans

print(f"\n{'='*50}")
print(f"K-MEANS CLUSTERING RESULTS (K={K_OPTIMAL})")
print(f"{'='*50}")
print(f"\nCustomers per Cluster:\n{data['Cluster'].value_counts().sort_index()}")

# ─────────────────────────────────────────────
# STEP 6: Visualize Clusters (K=5)
# ─────────────────────────────────────────────
COLORS = ['#e74c3c', '#2ecc71', '#3498db', '#f39c12', '#9b59b6']
CLUSTER_LABELS = [
    'Low Income, High Spend',
    'High Income, High Spend',
    'Medium Income, Medium Spend',
    'Low Income, Low Spend',
    'High Income, Low Spend',
]

plt.figure(figsize=(11, 8))

for i in range(K_OPTIMAL):
    mask = y_kmeans == i
    plt.scatter(
        X.iloc[mask, 0], X.iloc[mask, 1],
        s=100, color=COLORS[i], edgecolors='white',
        linewidths=0.6, alpha=0.85, label=f'Cluster {i+1}: {CLUSTER_LABELS[i]}'
    )

# Plot centroids
plt.scatter(
    kmeans.cluster_centers_[:, 0],
    kmeans.cluster_centers_[:, 1],
    s=350, marker='X', color='black', zorder=5,
    edgecolors='white', linewidths=1.5, label='Centroids'
)

plt.xlabel("Annual Income (k$)", fontsize=13)
plt.ylabel("Spending Score (1-100)", fontsize=13)
plt.title(f"Customer Segmentation — K-Means (K={K_OPTIMAL})", fontsize=15, fontweight='bold')
plt.legend(loc='upper left', fontsize=9.5, framealpha=0.9)
plt.grid(True, linestyle='--', alpha=0.3)
plt.tight_layout()
plt.savefig("03_clusters_k5.png", dpi=150)
plt.show()
print("✅ Saved: 03_clusters_k5.png")

# ─────────────────────────────────────────────
# STEP 7: Task 1 — Compare K=3 and K=7
# ─────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
PALETTES = {
    3: ['#e74c3c', '#3498db', '#2ecc71'],
    7: ['#e74c3c', '#2ecc71', '#3498db', '#f39c12', '#9b59b6', '#1abc9c', '#e67e22']
}

for ax, K in zip(axes, [3, 7]):
    km = KMeans(n_clusters=K, init='k-means++', random_state=42, n_init=10)
    labels = km.fit_predict(X)
    for i in range(K):
        mask = labels == i
        ax.scatter(X.iloc[mask, 0], X.iloc[mask, 1],
                   s=80, color=PALETTES[K][i], edgecolors='white',
                   linewidths=0.5, alpha=0.85, label=f'Cluster {i+1}')
    ax.scatter(km.cluster_centers_[:, 0], km.cluster_centers_[:, 1],
               s=280, marker='X', color='black', zorder=5,
               edgecolors='white', linewidths=1.5, label='Centroids')
    ax.set_xlabel("Annual Income (k$)", fontsize=12)
    ax.set_ylabel("Spending Score (1-100)", fontsize=12)
    ax.set_title(f"K-Means Clustering — K={K}", fontsize=13, fontweight='bold')
    ax.legend(fontsize=8, framealpha=0.85)
    ax.grid(True, linestyle='--', alpha=0.3)

plt.suptitle("Task 1: Comparison of K=3 vs K=7", fontsize=15, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig("04_task1_k3_vs_k7.png", dpi=150, bbox_inches='tight')
plt.show()
print("✅ Saved: 04_task1_k3_vs_k7.png")

# ─────────────────────────────────────────────
# STEP 8: Task 2 — Age vs Spending Score
# ─────────────────────────────────────────────
X2 = data[['Age', 'Spending Score (1-100)']]

# Elbow for Task 2
wcss2 = []
for i in range(1, 11):
    km2 = KMeans(n_clusters=i, init='k-means++', random_state=42, n_init=10)
    km2.fit(X2)
    wcss2.append(km2.inertia_)

km2_opt = KMeans(n_clusters=4, init='k-means++', random_state=42, n_init=10)
labels2 = km2_opt.fit_predict(X2)

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Elbow
axes[0].plot(range(1, 11), wcss2, marker='o', color='darkorange', linewidth=2,
             markersize=7, markerfacecolor='white', markeredgewidth=2)
axes[0].axvline(x=4, color='green', linestyle='--', alpha=0.7, label='Optimal K=4')
axes[0].set_xlabel("Number of Clusters (K)", fontsize=12)
axes[0].set_ylabel("WCSS", fontsize=12)
axes[0].set_title("Elbow Method — Age vs Spending Score", fontsize=13, fontweight='bold')
axes[0].legend()
axes[0].grid(True, linestyle='--', alpha=0.4)

# Clusters
colors2 = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12']
for i in range(4):
    mask = labels2 == i
    axes[1].scatter(X2.iloc[mask, 0], X2.iloc[mask, 1],
                    s=90, color=colors2[i], edgecolors='white',
                    linewidths=0.5, alpha=0.85, label=f'Cluster {i+1}')
axes[1].scatter(km2_opt.cluster_centers_[:, 0], km2_opt.cluster_centers_[:, 1],
                s=280, marker='X', color='black', zorder=5,
                edgecolors='white', linewidths=1.5, label='Centroids')
axes[1].set_xlabel("Age", fontsize=12)
axes[1].set_ylabel("Spending Score (1-100)", fontsize=12)
axes[1].set_title("Task 2: Clustering by Age & Spending Score", fontsize=13, fontweight='bold')
axes[1].legend(fontsize=9, framealpha=0.85)
axes[1].grid(True, linestyle='--', alpha=0.3)

plt.suptitle("Task 2: Age vs Spending Score Clustering", fontsize=15, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig("05_task2_age_spending.png", dpi=150, bbox_inches='tight')
plt.show()
print("✅ Saved: 05_task2_age_spending.png")

# ─────────────────────────────────────────────
# STEP 9: Cluster Summary Table
# ─────────────────────────────────────────────
print(f"\n{'='*55}")
print("CLUSTER SUMMARY — Mean Values per Cluster (K=5)")
print(f"{'='*55}")
summary = data.groupby('Cluster')[['Age', 'Annual Income (k$)', 'Spending Score (1-100)']].mean().round(1)
summary['Count'] = data['Cluster'].value_counts().sort_index()
summary['Profile'] = CLUSTER_LABELS
print(summary.to_string())

# ─────────────────────────────────────────────
# STEP 10: Save Output CSV
# ─────────────────────────────────────────────
data.to_csv("Customer_Clusters.csv", index=False)
print("\n✅ Saved: Customer_Clusters.csv")
print("\n🎯 All done! Lab 11 complete.")