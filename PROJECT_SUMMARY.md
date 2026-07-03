# 🎬 PROJECT SUMMARY — Netflix Intelligence Dashboard

## 2-Minute Interview Introduction

---

### What is the project?

The **Netflix Intelligence Dashboard** is an end-to-end data science project built in Python
and Streamlit. It combines two public datasets — the Netflix Titles catalogue (~8,800 titles)
and the TMDB 5000 Movies dataset (~4,800 titles) — to answer three questions:

1. **What patterns exist in Netflix content?** (EDA)
2. **If you liked this title, what should you watch next?** (Recommender)
3. **Will this movie be a hit or a flop?** (ML Classification)

---

### What does it do?

The project has **three interactive pages**:

**📊 EDA Dashboard** — Six Plotly charts explore the dataset: movies vs. TV show split,
top genres, content added by year, TMDB rating distribution, country breakdown, and a
popularity vs. rating scatter plot coloured by hit/flop label.

**🎯 Recommender System** — A content-based engine that concatenates genre, cast, description,
and keyword fields into a `content` string, vectorises the entire corpus with TF-IDF, and
returns the top-5 most similar titles using cosine similarity. No user data is required —
it works purely on content metadata.

**🤖 ML Prediction** — A Random Forest Classifier trained on TF-IDF content features plus
TMDB popularity score to predict whether a hypothetical title would be a hit (above-median
weighted success score) or a flop. The user enters a description and popularity estimate and
gets a prediction with a confidence score.

---

### Technical highlights

- **Data pipeline**: Netflix and TMDB data are cleaned independently then merged on a
  normalised title key. Feature engineering creates a combined text field and binary target.
- **TF-IDF** converts free text into a 5,000-dimension sparse vector, capturing genre, cast, and
  description signals without requiring manual feature extraction.
- **Random Forest** was chosen for its ability to handle mixed sparse/dense feature matrices
  without scaling, its robustness to noisy labels, and strong out-of-the-box accuracy.
- **Streamlit caching** (`@st.cache_data`, `@st.cache_resource`) prevents repeated model
  training — a 30-second operation reduced to a one-time cost per session.
- The project follows a **modular, layered architecture**: raw data → ETL → feature engineering
  → model training → Streamlit UI. Each layer is independently testable.

---

### Key EDA findings

- Movies outnumber TV Shows ~70/30 on Netflix
- International Movies, Dramas, and Comedies dominate the catalogue
- Netflix content additions surged from 2015–2019 before plateauing
- High TMDB popularity doesn't guarantee a high rating — the `success` score
  (`vote_average × vote_count`) balances both dimensions

---

### Dataset
- **Netflix Titles**: Kaggle public dataset (~8,800 rows)
- **TMDB 5000**: Kaggle public dataset (~4,800 movies + credits)
- **Merged output**: ~3,000 matched titles with full TMDB metadata

---

### Stack
Python · Streamlit · Pandas · scikit-learn · Plotly · SciPy · PyYAML
