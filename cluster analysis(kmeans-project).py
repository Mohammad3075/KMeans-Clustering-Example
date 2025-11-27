import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans

data = 500
feature = 2

X, clusternumber = make_blobs(n_samples=data, n_features=feature, centers=3,
                              cluster_std=1, shuffle=True, random_state=42, return_centers=False)


plt.scatter(X[:, 0], X[:, 1], c=clusternumber)
plt.xlabel("Feature 1")
plt.ylabel("feature 2")
plt.title("Scatter plot of 2D data (True Labels)")
plt.show()

kmeans = KMeans(n_clusters=3, random_state=42, n_init="auto")
kmeans.fit(X)

kmeans_labels = kmeans.labels_

cluster_means = kmeans.cluster_centers_

print("Final Centroids (Cluster Means):\n", cluster_means)

plt.scatter(X[:, 0], X[:, 1], c=kmeans_labels,
            alpha=0.5)
plt.scatter(cluster_means[:, 0], cluster_means[:, 1],
            c='red', marker='X', s=200, label='Centroids')

plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.title("K-Means Clustering Result with Centroids")
plt.legend()
plt.show()
