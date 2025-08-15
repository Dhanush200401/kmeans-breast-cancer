"""
K-Means Clustering on Breast Cancer Dataset
-------------------------------------------
Performs K-Means clustering, evaluates results, and generates visualizations.
Ready for standalone execution or Streamlit integration.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_breast_cancer
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix, classification_report, silhouette_score, accuracy_score


def load_and_scale_data():
    """Load breast cancer dataset and apply standard scaling."""
    data = load_breast_cancer()
    X = data.data
    y = data.target
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return X_scaled, y, data.feature_names


def apply_kmeans(X_scaled, n_clusters=2, random_state=42):
    """Apply K-Means clustering and return predictions & model."""
    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    y_pred = kmeans.fit_predict(X_scaled)
    return y_pred, kmeans


def evaluate_clustering(y_true, y_pred, X_scaled):
    """Evaluate clustering performance."""
    cm = confusion_matrix(y_true, y_pred)
    report = classification_report(y_true, y_pred, target_names=["Malignant", "Benign"])
    acc = accuracy_score(y_true, y_pred)
    silhouette = silhouette_score(X_scaled, y_pred)
    cluster_counts = pd.Series(y_pred).value_counts()
    return cm, report, acc, silhouette, cluster_counts


def plot_and_save(X_scaled, y_pred, y_true, kmeans, save_dir="images"):
    """Generate PCA scatter plots and save them."""
    os.makedirs(save_dir, exist_ok=True)
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)
    centers = pca.transform(kmeans.cluster_centers_)

    df = pd.DataFrame(X_pca, columns=['PC1', 'PC2'])
    df['Cluster'] = y_pred
    df['True Label'] = y_true

    # Plot by cluster
    plt.figure(figsize=(8, 6))
    sns.scatterplot(data=df, x='PC1', y='PC2', hue='Cluster', palette='Set1',
                    s=100, edgecolor='black', alpha=0.7)
    plt.title('K-Means Clustering')
    plt.legend(title="Cluster")
    plt.grid(True)
    plt.savefig(os.path.join(save_dir, "kmeans_clusters.png"))
    plt.close()

    # Plot by true label
    plt.figure(figsize=(8, 6))
    sns.scatterplot(data=df, x='PC1', y='PC2', hue='True Label', palette='coolwarm',
                    s=100, edgecolor='black', alpha=0.7)
    plt.title('True Labels')
    plt.legend(title="True Label")
    plt.grid(True)
    plt.savefig(os.path.join(save_dir, "true_labels.png"))
    plt.close()

    # Plot with centroids
    plt.figure(figsize=(8, 6))
    sns.scatterplot(data=df, x='PC1', y='PC2', hue='Cluster', palette='Set1',
                    s=100, edgecolor='black', alpha=0.7)
    plt.scatter(centers[:, 0], centers[:, 1], s=200, c='red', marker='X', label='Centroids')
    plt.title('K-Means Clustering with Centroids')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(save_dir, "kmeans_centroids.png"))
    plt.close()


if __name__ == "__main__":
    # Load and scale data
    X_scaled, y_true, feature_names = load_and_scale_data()

    # Apply K-Means
    y_pred, kmeans_model = apply_kmeans(X_scaled, n_clusters=2)

    # Evaluate
    cm, report, acc, silhouette, cluster_counts = evaluate_clustering(y_true, y_pred, X_scaled)

    print("Confusion Matrix:\n", cm)
    print("\nClassification Report:\n", report)
    print(f"Accuracy: {acc:.4f}")
    print(f"Silhouette Score: {silhouette:.4f}")
    print("\nCluster Distribution:\n", cluster_counts)

    # Generate and save plots
    plot_and_save(X_scaled, y_pred, y_true, kmeans_model)
    print("\nPlots saved in 'images/' folder.")
