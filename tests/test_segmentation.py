"""Contract tests — fail against the starter stubs; make them pass."""
import numpy as np
import pandas as pd
from segmentation import clean_customers, scale_features, fit_predict


def _toy(n=120):
    """Tiny frame with the same dirt as the real data: a '$1,200' string,
    a missing monetary_value, and two clearly-separated blobs."""
    rng = np.random.default_rng(0)
    half = n // 2
    rows = []
    for i in range(n):
        high = i < half  # two well-separated groups
        rows.append({
            "customer_id": f"CU{i}",
            "recency_days": int(rng.integers(0, 30) if high else rng.integers(200, 260)),
            "frequency": int(rng.integers(25, 40) if high else rng.integers(1, 6)),
            "monetary_value": round(float(rng.uniform(2000, 3000) if high else rng.uniform(100, 400)), 2),
            "tenure_months": int(rng.integers(40, 60) if high else rng.integers(1, 10)),
            "age": int(rng.integers(35, 50) if high else rng.integers(20, 30)),
            "avg_basket_size": round(float(rng.uniform(120, 160) if high else rng.uniform(20, 50)), 2),
        })
    df = pd.DataFrame(rows)
    # monetary_value arrives mixed-type (as in the real CSV): mostly numbers,
    # some "$1,200" strings, some blank. Store as strings so the cleaner has to
    # parse it, and inject the dirt the cleaner must handle.
    df["monetary_value"] = df["monetary_value"].map(lambda v: f"{v:.2f}")
    df.loc[0, "monetary_value"] = "$1,200"   # mixed-format string
    df.loc[1, "monetary_value"] = ""          # missing
    return df


def test_clean_parses_money_and_fills_missing():
    out = clean_customers(_toy())
    assert "customer_id" not in out.columns
    assert pd.api.types.is_numeric_dtype(out["monetary_value"])
    assert float(out.loc[0, "monetary_value"]) == 1200.0   # "$1,200" -> 1200.0
    assert out.isna().sum().sum() == 0                      # missing filled


def test_scale_features_standardises():
    X = scale_features(clean_customers(_toy()))
    X = np.asarray(X)
    assert X.shape == (120, 6)
    assert np.allclose(X.mean(axis=0), 0, atol=1e-6)        # zero mean
    assert np.allclose(X.std(axis=0), 1, atol=1e-2)         # unit variance


def test_fit_predict_returns_k_labels_for_n_rows():
    X = scale_features(clean_customers(_toy()))
    labels = np.asarray(fit_predict(X, k=2))
    assert len(labels) == 120                               # one label per row
    assert len(set(labels.tolist())) == 2                   # exactly k clusters
