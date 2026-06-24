"""
Data loading + cleaning + scaling. Clustering happens on *scaled* numeric
features only — raw RFM lets monetary_value dominate the distance maths.
Tests define the contract.
"""
from __future__ import annotations
import pandas as pd

FEATURES = ["recency_days", "frequency", "monetary_value",
            "tenure_months", "age", "avg_basket_size"]


def clean_customers(df: pd.DataFrame) -> pd.DataFrame:
    """Return a clean numeric feature frame ready to scale.

    TODO:
      - drop `customer_id`
      - parse `monetary_value` to float: strip '$' and thousands ',' so
        "$1,200" -> 1200.0
      - fill missing `monetary_value` (e.g. with the median) — no NaNs left
      - keep only the numeric FEATURES columns, all numeric, no missing values
    """
    raise NotImplementedError("Implement clean_customers")


def scale_features(df: pd.DataFrame):
    """Standardise the feature columns (zero mean, unit variance).

    TODO: return a 2-D array (n_rows x n_features) of standardised values,
    e.g. with sklearn's StandardScaler. Same row order as the input.
    """
    raise NotImplementedError("Implement scale_features")
