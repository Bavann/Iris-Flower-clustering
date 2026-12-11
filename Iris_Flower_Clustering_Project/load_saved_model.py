"""Example: load the saved model bundle and cluster a new flower sample."""
import joblib
import pandas as pd

bundle = joblib.load("models/iris_clustering_pipeline.joblib")

# Values are in the same feature order used by the Iris dataset:
# sepal length, sepal width, petal length, petal width (cm).
sample = pd.DataFrame(
    [[5.1, 3.5, 1.4, 0.2]],
    columns=bundle["feature_names"]
)

sample_scaled = bundle["scaler"].transform(sample)
cluster = bundle["kmeans"].predict(sample_scaled)[0]
print(f"Predicted cluster for sample: {cluster}")
