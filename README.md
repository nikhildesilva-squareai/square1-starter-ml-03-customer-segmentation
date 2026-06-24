# Customer Segmentation Dashboard — Square 1 AI starter

**Part of [Square 1 AI](https://square1-tutor.vercel.app) · Machine Learning · Project 3.**

✅ **Data included.** The dataset is committed in [`dataset/`](dataset/) and is the **same standardized dataset every learner uses** — so results are comparable. It is 100% synthetic and Square 1-owned (no third-party or personal data). You can also download it as a single file from the project page on Square 1.

To run the commands below, copy the files into `data/` (`mkdir -p data && cp -r dataset/* data/`) or point the commands straight at `dataset/`.

MIT licensed — fork it, build on it, put it in your portfolio.

---

# Customer Segmentation Dashboard — starter

Starter for Square 1 AI **Machine Learning · Project 3**. Discover real customer segments with K-means, then ship a dashboard.

## Setup
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Get the data
Download `customers.csv` from your project page (Resources → Dataset) into `data/`.

## Your task
Three tests define the contract — they fail until you implement the stubs in `segmentation/data.py` and `segmentation/model.py`:
```bash
pytest -q
streamlit run app.py
```
Pipeline: `clean_customers` (parse `"$1,200"` → 1200.0, fill missing spend, drop the id) → `scale_features` (standardise — don't cluster on raw RFM) → choose **k** with the elbow + silhouette → `fit_predict` → `profile_segments` → name each segment and build the dashboard.

There is **no label column** — discovering the groups is the project. Pick a k you can defend on the data *and* the business, then write up the named segments with one marketing action each. Full brief, rubric, and references are on your Square 1 project page. MIT licensed.
