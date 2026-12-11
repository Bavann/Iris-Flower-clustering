import pandas as pd
from sklearn.metrics import adjusted_rand_score, silhouette_score

def compare_with_true_labels(cluster_labels, true_labels, target_names):
    table = pd.crosstab(
        pd.Series(cluster_labels, name="Predicted cluster"),
        pd.Series([target_names[int(i)] for i in true_labels], name="True species")
    )
    ari = adjusted_rand_score(true_labels, cluster_labels)
    return table, ari

def get_silhouette_score(X_scaled, cluster_labels):
    return silhouette_score(X_scaled, cluster_labels)
