# 📋 INTERVIEW NOTES — Netflix Intelligence Dashboard

> A technical deep-dive covering every aspect of the project — architecture,
> algorithms, pipeline decisions, and answers to common interview questions.

---

## 1. Project Architecture

```
netflix_intelligence_dashboard/
├── app/               ← Streamlit UI (presentation layer)
│   ├── app.py         ← Home page, KPI cards, project overview
│   └── pages/         ← Streamlit multi-page app (auto-discovered)
│       ├── 1_EDA.py           ← 6 Plotly charts + summary metrics
│       ├── 2_Recommender.py   ← Content-based recommender UI
│       └── 3_ML_Model.py      ← Hit/Flop classifier UI
│
├── src/               ← Core library (pure Python, no Streamlit)
│   ├── data/          ← ETL: load → clean → merge
│   ├── features/      ← Feature engineering (TF-IDF input + targets)
│   ├── models/        ← Training (RF Regressor + Classifier) + inference
│   ├── recommender/   ← Cosine similarity engine
│   └── sql/           ← Schema + analytical queries (production reference)
│
├── data/
│   ├── raw/           ← Source CSVs (never modified)
│   └── processed/     ← cleaned_data.csv (pipeline output)
│
├── config/config.yaml ← Centralised hyperparameters + file paths
└── main.py            ← CLI: runs the full ETL + train pipeline end-to-end
```

**Design principles:**
- **Separation of concerns**: UI (app/) is completely decoupled from business logic (src/)
- **Idempotent pipeline**: `main.py` can be re-run at any time; it overwrites `cleaned_data.csv`
- **Cached inference**: Streamlit pages use `@st.cache_data` / `@st.cache_resource` so models are
  trained only once per session, not on every widget interaction

---

## 2. Data Preprocessing

### Datasets
| Dataset | Rows | Purpose |
|---------|------|---------|
| `netflix_titles.csv` | ~8,800 | Genre tags, country, description, release year |
| `tmdb_5000_movies.csv` | ~4,800 | Popularity, vote_average, vote_count, genres, keywords |
| `tmdb_5000_credits.csv` | ~4,800 | Cast and crew (JSON-encoded) |

### Netflix Cleaning (`clean_netflix_data`)
1. **Deduplication** — `drop_duplicates()` removes exact duplicate rows
2. **Missing values** — `director`, `cast`, `country` filled with `'Unknown'`
3. **Date parsing** — `date_added` parsed to datetime, errors coerced to `NaT`
4. **Duration normalisation** — regex extracts the integer from strings like `"90 min"` or `"2 Seasons"`
5. **Text lowercasing** — `listed_in` and `description` lowercased for consistent TF-IDF tokenisation

### TMDB Cleaning (`clean_tmdb_data`)
1. **Merge** — movies and credits joined on `title`
2. **JSON parsing** — `genres` and `keywords` columns contain JSON-encoded lists of dicts; parsed with `ast.literal_eval` to extract `name` fields
3. **Cast extraction** — top-5 cast names extracted from the JSON `cast` column

### Merging (`merge_datasets`)
- Titles are normalised (lowercased, stripped) into a `clean_title` key
- Left join: all Netflix titles are preserved; TMDB columns are `NaN` where no match exists
- After merge, columns are disambiguated with `_x` / `_y` suffixes by Pandas

### Feature Engineering (`build_features.py`)
1. **Column selection** — 8 columns kept from the ~40+ merged columns
2. **Content string** — `listed_in + cast_x + description + genres` concatenated into a single `content` field. Each component is coerced to a safe string to prevent `TypeError` on NaN values
3. **Missing value imputation** — `popularity`, `vote_average`, `vote_count` filled with `0`
4. **Regression target** (`success`) — `vote_average × vote_count` (weighted quality score)
5. **Classification target** (`hit`) — binary: 1 if `success > median(success)` else 0

---

## 3. Recommendation Algorithm

### Method: Content-Based Filtering with TF-IDF + Cosine Similarity

**Step 1 — Content field:**
Each title has a `content` string = `genre + cast + description + TMDB genres`. This acts as a
"document" representing the title.

**Step 2 — TF-IDF Vectorisation:**
```
TfidfVectorizer(stop_words='english')
```
- Converts the content corpus into a sparse term-frequency matrix
- TF (term frequency) weights: how often a word appears in *this* title's content
- IDF (inverse document frequency) weights: penalises words common across all titles
- Result: each title becomes a high-dimensional vector where rare, meaningful words have higher weight

**Step 3 — Cosine Similarity:**
```python
cosine_similarity(tfidf_matrix)  # → (n × n) matrix
```
- Measures the angle between two document vectors (independent of magnitude)
- Score of 1.0 = identical; 0.0 = completely different

**Step 4 — Retrieval:**
- Given a query title, fetch its row from the similarity matrix
- Sort all other titles by similarity score (descending)
- Return top-5 (excluding the query title itself)

**Why content-based over collaborative filtering?**
- No user-item interaction data available
- Works well for cold-start: can recommend any new title immediately
- Interpretable: similarity driven by observable content features

---

## 4. Machine Learning Pipeline

### Feature Matrix Construction
```python
TfidfVectorizer(max_features=5000, stop_words='english')
    .fit_transform(df['content'])           # → (n, 5000) sparse matrix

hstack([text_features, df[['popularity']]])  # → (n, 5001) sparse matrix
```

### Train / Test Split
```python
train_test_split(X, y, test_size=0.2, random_state=42)
# 80% training, 20% held-out test set
```

### Model A — Regression (`train_model`)
- Target: `success = vote_average × vote_count`
- Model: `RandomForestRegressor(n_estimators=100, random_state=42)`
- Metric: RMSE on test set

### Model B — Classification (`train_classifier`)
- Target: `hit = 1 if success > median else 0`
- Model: `RandomForestClassifier(n_estimators=100, random_state=42)`
- Metric: Accuracy on test set

### Inference (`predict_hit`)
```python
text_vec = tfidf.transform([user_description])       # use fitted vocab
X = hstack([text_vec, [[user_popularity]]])
prediction = model.predict(X)[0]                     # 0 or 1
probability = model.predict_proba(X)[0][1]           # hit confidence
```

---

## 5. Why Random Forest?

| Criterion | Random Forest Advantage |
|-----------|------------------------|
| **Mixed feature types** | Handles sparse TF-IDF (5000 dims) + dense numeric (popularity) in the same matrix without issues |
| **No feature scaling** | Tree splits are based on thresholds, not distances — no need for StandardScaler |
| **Robustness** | Ensemble of 100 trees with bootstrapped samples and random feature subsets reduces overfitting |
| **Noise tolerance** | Netflix/TMDB labels are inherently noisy; RF's averaging smooths out noise |
| **Feature importance** | Can extract which TF-IDF tokens or the popularity score drive predictions most — useful for explainability |
| **Out-of-the-box performance** | RF consistently achieves strong baselines without hyperparameter tuning |
| **Comparison** | Tried over: Logistic Regression (worse on sparse high-dim data without regularisation tuning), SVM (slow on 5001-dim sparse matrix), Gradient Boosting (better accuracy but far slower to train for a demo) |

---

## 6. Important EDA Findings

1. **Movies dominate**: ~70% of Netflix content is Movies vs. ~30% TV Shows
2. **Genre concentration**: International Movies, Dramas, and Comedies account for the majority of titles — content is not uniformly distributed across genres
3. **Release year surge**: Netflix content additions surged from 2015 to 2019, then plateaued — reflecting Netflix's original content push
4. **Rating distribution**: TMDB vote averages cluster tightly between 6.0–7.5; very few titles score below 4 or above 9, suggesting the dataset skews toward established, reviewed content
5. **Country concentration**: The US and India produce the lion's share of Netflix content; other markets are significantly smaller
6. **Popularity ≠ Rating**: The scatter plot reveals that high popularity doesn't guarantee a high rating — some viral titles are rated poorly. Hits in this project are defined by a weighted `success = vote_average × vote_count` score, which balances both dimensions
7. **Class balance**: The `hit` binary label is approximately 50/50 by design (median split), which avoids class imbalance issues in the classifier

---

## 7. Challenges Faced

| Challenge | Resolution |
|-----------|-----------|
| **NaN in string concatenation** | `cast_x` and other text columns contained NaN after the left-join merge. Added `_safe_str()` helper and `.fillna('').astype(str)` coercions before concatenation to prevent `TypeError` |
| **`import ast` mid-file** | Original `clean_data.py` had the import at line 29 (after the first function). Moved to top of file per PEP 8 |
| **Performance on every page load** | Without caching, `build_similarity_matrix` and `train_classifier` ran on every Streamlit interaction (30+ seconds each). Fixed with `@st.cache_resource` |
| **Import path issues** | Streamlit pages live in `app/pages/`; relative imports to `src/` fail without `sys.path.append` to the project root. Added at the top of every page |
| **Title mismatch on merge** | Netflix and TMDB title strings have different casing, spacing, and punctuation. Added `preprocess_title()` to normalise before joining |
| **Empty `predict.py`** | No inference utility existed; built `predict_hit()` to provide a clean interface for the Streamlit page, returning a structured dict with label and probability |
| **Recommender crashes on unknown title** | Original code did `df[...].index[0]` without checking for empty result → `IndexError`. Added `matches.empty` guard |

---

## 8. Future Improvements

| Area | Improvement |
|------|------------|
| **Recommendation** | Add collaborative filtering (user-based or matrix factorisation) once user interaction logs are available |
| **Recommendation** | Use sentence embeddings (e.g. `sentence-transformers`) instead of bag-of-words TF-IDF for semantic similarity |
| **ML Model** | Add GridSearchCV / RandomizedSearchCV for hyperparameter tuning |
| **ML Model** | Add more numeric features: `runtime`, `budget`, `revenue`, `release_year` |
| **ML Model** | Use SHAP values for model interpretability |
| **Data** | Incorporate real-time TMDB API data instead of static CSV snapshots |
| **Database** | Connect to PostgreSQL using the provided `schema.sql` instead of reading from CSV on every startup |
| **Testing** | Add unit tests for all `src/` functions using `pytest` |
| **Deployment** | Containerise with Docker; deploy to Streamlit Cloud or AWS EC2 |
| **UI** | Add user authentication so multiple users can have personalised recommendation histories |
