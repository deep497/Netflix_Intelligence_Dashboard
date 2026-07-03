# 🎬 Netflix Intelligence Dashboard

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.32%2B-red?logo=streamlit)](https://streamlit.io)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4%2B-orange)](https://scikit-learn.org)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

A full-stack data science project that combines the **Netflix Titles dataset**
with the **TMDB 5000 Movies dataset** to deliver interactive exploratory
analysis, a content-based recommendation engine, and a machine-learning
hit/flop classifier — all served through a Streamlit dashboard.

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| 📊 **EDA Dashboard** | 6 interactive Plotly charts: type distribution, top genres, year trends, rating histogram, country breakdown, and hit/flop scatter |
| 🎯 **Recommender System** | Content-based TF-IDF + cosine similarity engine returning the top-5 most similar titles |
| 🤖 **ML Prediction** | Random Forest Classifier predicting Hit vs. Flop with confidence score |
| 🏠 **Home Page** | KPI summary cards and project overview |

---

## 🏗️ Project Architecture

```
netflix_intelligence_dashboard/
│
├── app/                        # Streamlit application
│   ├── app.py                  # Home page (entry point)
│   └── pages/
│       ├── 1_EDA.py            # EDA Dashboard (6 Plotly charts)
│       ├── 2_Recommender.py    # Movie Recommender page
│       └── 3_ML_Model.py       # Hit / Flop ML Prediction page
│
├── src/                        # Core Python library
│   ├── data/
│   │   ├── load_data.py        # CSV loading utilities
│   │   ├── clean_data.py       # Netflix + TMDB data cleaning
│   │   └── merge_data.py       # Title normalisation & left-join merge
│   ├── features/
│   │   └── build_features.py   # Feature engineering pipeline
│   ├── models/
│   │   ├── train_model.py      # RF Regressor + RF Classifier training
│   │   └── predict.py          # Inference wrapper (predict_hit)
│   ├── recommender/
│   │   └── recommender.py      # TF-IDF cosine similarity engine
│   └── sql/
│       ├── schema.sql          # Database schema (production reference)
│       └── queries.sql         # Analytical SQL queries
│
├── data/
│   ├── raw/                    # Source CSV files (not committed to git)
│   │   ├── netflix_titles.csv
│   │   ├── tmdb_5000_movies.csv
│   │   └── tmdb_5000_credits.csv
│   └── processed/
│       └── cleaned_data.csv    # Output of main.py pipeline
│
├── config/
│   └── config.yaml             # Centralised configuration (paths, hyperparams)
│
├── notebooks/                  # Jupyter notebooks (exploratory work)
├── main.py                     # End-to-end pipeline runner (CLI)
├── requirements.txt
├── README.md
├── INTERVIEW_NOTES.md
└── PROJECT_SUMMARY.md
```

---

## 🚀 Quick Start

### 1. Clone & install dependencies

```bash
git clone https://github.com/your-username/netflix-intelligence-dashboard.git
cd netflix_intelligence_dashboard

# Install all dependencies (Python 3.10+ required)
pip install -r requirements.txt
```

### 2. Prepare the data

Place the raw CSV files in `data/raw/`:
- `netflix_titles.csv` — from [Kaggle Netflix Dataset](https://www.kaggle.com/datasets/shivamb/netflix-shows)
- `tmdb_5000_movies.csv` — from [Kaggle TMDB 5000](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata)
- `tmdb_5000_credits.csv` — from same TMDB dataset above

Then run the data pipeline:

```bash
python main.py
```

This will generate `data/processed/cleaned_data.csv`.

### 3. Launch the dashboard

```bash
streamlit run app/app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## 📊 Data Pipeline

```
Raw CSVs
  ↓  load_data.py        — pd.read_csv
  ↓  clean_data.py       — dedup, fill NaN, parse dates, extract cast/genres
  ↓  merge_data.py       — normalise titles, left-join Netflix ↔ TMDB
  ↓  build_features.py   — select columns, build 'content' string, create targets
  ↓  cleaned_data.csv    — persisted to data/processed/
```

---

## 🤖 ML Pipeline

```
cleaned_data.csv
  ↓  TfidfVectorizer(max_features=5000) on 'content' column
  ↓  hstack with 'popularity' numeric column
  ↓  train_test_split(test_size=0.2, random_state=42)
  ↓  RandomForestClassifier(n_estimators=100) — predict hit/flop
  ↓  accuracy_score on held-out test set
```

---

## 📁 Datasets

| Dataset | Source | Rows | Key Columns |
|---------|--------|------|-------------|
| Netflix Titles | Kaggle | ~8,800 | title, type, listed_in, country, release_year, description |
| TMDB 5000 Movies | Kaggle | ~5,000 | title, genres, keywords, popularity, vote_average, vote_count |
| TMDB 5000 Credits | Kaggle | ~5,000 | title, cast, crew |

---

## 🛠️ Tech Stack

- **Python 3.10+**
- **Streamlit** — interactive dashboard
- **Pandas / NumPy** — data processing
- **scikit-learn** — TF-IDF, Random Forest, cosine similarity
- **Plotly Express** — interactive charts
- **SciPy** — sparse matrix operations
- **PyYAML** — configuration management

---

## 📝 License

MIT — free to use, modify, and distribute.
