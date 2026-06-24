"""
Clustering + segment profiling. Fit K-means on the SCALED features with a fixed
seed. Choose k with the elbow + silhouette (see the brief) — don't hard-code it
blindly. Tests define the contract for fit_predict.
"""
from __future__ import annotations


def fit_predict(X, k: int, random_state: int = 42):
    """Fit K-means with `k` clusters on scaled features X and return labels.

    TODO: return one integer cluster label per row (length == len(X)),
    with labels in range [0, k). Use a fixed random_state for reproducibility.
    """
    raise NotImplementedError("Implement fit_predict")


def profile_segments(df, labels):
    """Summarise each segment for naming.

    TODO: return a per-cluster table of the mean feature values (one row per
    label) plus the segment size, so each cluster can be read and named
    ("Champions", "At-risk", ...).
    """
    raise NotImplementedError("Implement profile_segments")
