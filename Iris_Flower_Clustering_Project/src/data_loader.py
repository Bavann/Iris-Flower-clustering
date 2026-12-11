from sklearn.datasets import load_iris
import pandas as pd

def load_iris_data():
    """Return feature DataFrame, true labels, and target names."""
    iris = load_iris(as_frame=True)
    X = iris.data.copy()
    y = iris.target.copy()
    return X, y, list(iris.target_names)
