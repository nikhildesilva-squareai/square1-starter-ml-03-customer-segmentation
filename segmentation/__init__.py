"""Customer Segmentation Dashboard — Square 1 AI starter."""
from .data import clean_customers, scale_features
from .model import fit_predict, profile_segments

__all__ = ["clean_customers", "scale_features", "fit_predict", "profile_segments"]
