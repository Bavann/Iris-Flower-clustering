from sklearn.cluster import KMeans

def elbow_inertia(X_scaled, k_values=range(1, 11)):
    values = []
    for k in k_values:
        model = KMeans(n_clusters=k, random_state=42, n_init=10)
        model.fit(X_scaled)
        values.append(model.inertia_)
    return list(k_values), values

def fit_kmeans(X_scaled, n_clusters=3):
    model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = model.fit_predict(X_scaled)
    return model, labels
