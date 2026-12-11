import os
import joblib

from src.data_loader import load_iris_data
from src.preprocessing import scale_features, reduce_with_pca
from src.clustering import elbow_inertia, fit_kmeans
from src.evaluation import compare_with_true_labels, get_silhouette_score
from src.visualization import (
    save_elbow_plot, save_cluster_plot, save_true_species_plot
)

def main():
    os.makedirs("models", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    print("\\n=== Iris Flower Clustering Project ===")
    X, y, target_names = load_iris_data()
    print(f"Dataset loaded: {X.shape[0]} rows, {X.shape[1]} features")
    print("Features:", ", ".join(X.columns))

    # Scale the measurements because K-Means uses distances.
    X_scaled, scaler = scale_features(X)

    # Elbow method: inspect inertia for K values 1 through 10.
    k_values, inertias = elbow_inertia(X_scaled)
    print("\\nElbow method (K : inertia):")
    for k, inertia in zip(k_values, inertias):
        print(f"{k}: {inertia:.3f}")
    save_elbow_plot(k_values, inertias)

    # Assignment requirement: K-Means with k=3.
    kmeans_model, cluster_labels = fit_kmeans(X_scaled, n_clusters=3)

    # PCA is used to reduce four dimensions to two for visualization.
    X_pca, pca = reduce_with_pca(X_scaled, n_components=2)
    explained = pca.explained_variance_ratio_.sum() * 100
    print(f"\\nPCA: first 2 components explain {explained:.2f}% of variance")

    table, ari = compare_with_true_labels(cluster_labels, y, target_names)
    print("\\nPredicted clusters compared with true species:")
    print(table)
    print(f"\\nAdjusted Rand Index (comparison metric): {ari:.3f}")
    print(f"Silhouette score (cluster separation): {get_silhouette_score(X_scaled, cluster_labels):.3f}")

    save_cluster_plot(X_pca, cluster_labels)
    save_true_species_plot(X_pca, y, target_names)

    # Save reusable fitted objects.
    joblib.dump(
        {"scaler": scaler, "kmeans": kmeans_model, "pca": pca,
         "feature_names": list(X.columns)},
        "models/iris_clustering_pipeline.joblib"
    )

    # Save a CSV containing original data and assigned cluster IDs.
    result = X.copy()
    result["true_species"] = [target_names[int(i)] for i in y]
    result["predicted_cluster"] = cluster_labels
    result.to_csv("outputs/clustered_iris_results.csv", index=False)

    print("\\nCompleted successfully!")
    print("Charts and result CSV: outputs/")
    print("Saved model: models/iris_clustering_pipeline.joblib")

if __name__ == "__main__":
    main()
