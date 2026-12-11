import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def ensure_output_dir(path="outputs"):
    os.makedirs(path, exist_ok=True)

def save_elbow_plot(k_values, inertias, output_path="outputs/elbow_method.png"):
    ensure_output_dir()
    plt.figure(figsize=(8, 5))
    plt.plot(k_values, inertias, marker="o")
    plt.title("Elbow Method for Choosing K")
    plt.xlabel("Number of clusters (K)")
    plt.ylabel("Inertia")
    plt.xticks(k_values)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()

def save_cluster_plot(X_pca, cluster_labels, output_path="outputs/kmeans_clusters_pca.png"):
    ensure_output_dir()
    plt.figure(figsize=(8, 5))
    scatter = plt.scatter(
        X_pca[:, 0], X_pca[:, 1],
        c=cluster_labels, cmap="viridis", s=45, edgecolor="black", linewidth=0.3
    )
    plt.title("Iris K-Means Clusters (PCA 2D View)")
    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")
    plt.legend(*scatter.legend_elements(), title="Cluster")
    plt.grid(True, alpha=0.2)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()

def save_true_species_plot(X_pca, true_labels, target_names,
                           output_path="outputs/true_species_pca.png"):
    ensure_output_dir()
    plt.figure(figsize=(8, 5))
    scatter = plt.scatter(
        X_pca[:, 0], X_pca[:, 1],
        c=true_labels, cmap="viridis", s=45, edgecolor="black", linewidth=0.3
    )
    handles, _ = scatter.legend_elements()
    plt.legend(handles, target_names, title="True species")
    plt.title("Actual Iris Species (PCA 2D View)")
    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")
    plt.grid(True, alpha=0.2)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
