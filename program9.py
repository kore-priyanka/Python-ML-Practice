


import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import (
    silhouette_score,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from scipy.optimize import linear_sum_assignment

# Step 1: Load Iris dataset
iris = load_iris()

# Select Sepal Length and Petal Length
X = iris.data[:, [0, 2]]

# Actual species labels (only for evaluation)
y = iris.target

# Step 2: K-Means Clustering
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)

kmeans_labels = kmeans.fit_predict(X)

# Step 3: Hierarchical Clustering
hc = AgglomerativeClustering(n_clusters=3)

hc_labels = hc.fit_predict(X)


# Step 4: Function to calculate metrics
def evaluate_model(actual, predicted):

    # Match cluster labels with actual species labels
    cm = confusion_matrix(actual, predicted)

    row, col = linear_sum_assignment(-cm)

    mapping = dict(zip(col, row))

    predicted = np.array([mapping[i] for i in predicted])

    # Confusion Matrix
    cm = confusion_matrix(actual, predicted)

    print("Confusion Matrix:")
    print(cm)

    # Evaluation Metrics
    print("Accuracy:", accuracy_score(actual, predicted))

    print("Precision:", precision_score(
        actual, predicted, average="macro"
    ))

    print("Recall:", recall_score(
        actual, predicted, average="macro"
    ))

    print("F1 Score:", f1_score(
        actual, predicted, average="macro"
    ))


# Step 5: Evaluate K-Means
print("\nK-Means Clustering")

print("Silhouette Score:",
      silhouette_score(X, kmeans_labels))

evaluate_model(y, kmeans_labels)


# Step 6: Evaluate Hierarchical Clustering
print("\nHierarchical Clustering")

print("Silhouette Score:",
      silhouette_score(X, hc_labels))

evaluate_model(y, hc_labels)


# Step 7: Visualize Clusters
plt.figure(figsize=(12, 5))

# K-Means Plot
plt.subplot(1, 2, 1)

plt.scatter(
    X[:, 0], X[:, 1],
    c=kmeans_labels,
    cmap="viridis"
)

plt.xlabel("Sepal Length")
plt.ylabel("Petal Length")
plt.title("K-Means Clustering")


# Hierarchical Plot
plt.subplot(1, 2, 2)

plt.scatter(
    X[:, 0], X[:, 1],
    c=hc_labels,
    cmap="viridis"
)

plt.xlabel("Sepal Length")
plt.ylabel("Petal Length")
plt.title("Hierarchical Clustering")

plt.tight_layout()
plt.show()
