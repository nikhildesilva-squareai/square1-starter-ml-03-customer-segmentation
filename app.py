"""
Streamlit dashboard:  streamlit run app.py

Wires the segmentation/ functions into an interactive view for a non-technical
stakeholder: segment sizes, a profile table, and a feature comparison. Fill in
the stubs in segmentation/ first (pytest -q), then build this out.
"""
import pandas as pd
import streamlit as st

from segmentation import clean_customers, scale_features, fit_predict, profile_segments

st.set_page_config(page_title="Customer Segmentation", layout="wide")
st.title("Customer Segmentation Dashboard")

raw = pd.read_csv("data/customers.csv")
features = clean_customers(raw)
X = scale_features(features)

k = st.sidebar.slider("Number of segments (k)", min_value=2, max_value=8, value=4)
labels = fit_predict(X, k=k)
features = features.assign(segment=labels)

st.subheader("Segment sizes")
st.bar_chart(features["segment"].value_counts().sort_index())

st.subheader("Segment profiles")
st.dataframe(profile_segments(features, labels))

# TODO: name each segment, add a feature-comparison chart, and let the user
# drill into a single segment. Consider a PCA 2-D scatter as a stretch goal.
