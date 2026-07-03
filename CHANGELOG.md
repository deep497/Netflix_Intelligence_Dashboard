# CHANGELOG — Netflix Intelligence Dashboard

All notable changes made during the interview-readiness preparation sprint.

---

## [1.1.0] — 2024-07 (Interview Preparation Release)

### 🐛 Bug Fixes

| File | Bug Fixed |
|------|-----------|
| `src/data/clean_data.py` | `import ast` was placed at line 29 (mid-file, after a function definition). Moved to the top of the file per PEP 8. |
| `src/features/build_features.py` | `create_content_feature()` concatenated strings without handling `NaN` or `list` values in `cast_x` — would throw `TypeError` at runtime. Added `_safe_str()` helper and safe `.fillna('').astype(str)` coercions before concatenation. |
| `src/recommender/recommender.py` | `recommend()` called `.index[0]` on a potentially empty DataFrame — would throw `IndexError` for unknown titles. Added `matches.empty` guard returning `[]`. |
| `app/pages/3_ML_Model.py` | `from scipy.sparse import hstack` was imported inside a button callback (inside `if st.button`). Moved to top of file per PEP 8. |
| `src/recommender/recommender.py` | `tfidf.fit_transform(df['content'])` called without `.fillna('')` — would crash if any content field was `NaN`. Added `.fillna('')` before transform. |

---

### ✨ New Files Created

| File | Description |
|------|-------------|
| `src/__init__.py` | Python package marker for the `src` directory |
| `src/data/__init__.py` | Python package marker for `src.data` |
| `src/features/__init__.py` | Python package marker for `src.features` |
| `src/models/__init__.py` | Python package marker for `src.models` |
| `src/recommender/__init__.py` | Python package marker for `src.recommender` |
| `src/models/predict.py` | Inference utility: `predict_hit(model, tfidf, description, popularity)` returning structured `{label, prediction, probability}` dict |
| `INTERVIEW_NOTES.md` | Deep-dive technical reference covering architecture, preprocessing, recommendation algorithm, ML pipeline, why Random Forest, EDA findings, challenges, and future improvements |
| `PROJECT_SUMMARY.md` | Concise 2-minute interview introduction covering all major project aspects |
| `CHANGELOG.md` | This file |

---

### 📝 Files Modified

#### `requirements.txt` (was empty)
- Added all project dependencies with minimum version constraints:
  `streamlit`, `pandas`, `numpy`, `scikit-learn`, `scipy`, `matplotlib`, `seaborn`, `plotly`, `pyyaml`

#### `config/config.yaml` (was empty)
- Added centralised configuration: data paths (raw + processed), model hyperparameters
  (`tfidf_max_features`, `test_size`, `random_state`, `n_estimators`, `top_k_recommendations`),
  and app settings (`title`, `page_icon`, `layout`)

#### `README.md` (was empty)
- Full professional README with badges, feature table, project architecture diagram,
  quick start guide, data pipeline diagram, ML pipeline diagram, datasets table, and tech stack

#### `app/app.py` (was empty)
- Built complete home page with:
  - `st.set_page_config` (wide layout, Netflix icon)
  - Custom CSS (metric card styling, red accent colours)
  - `@st.cache_data` for CSV loading
  - 5 KPI metric cards: Total Titles, Movies, TV Shows, Countries, Avg Rating
  - Project overview section with 3 feature cards
  - Tech stack comparison table
  - Footer caption

#### `app/pages/1_EDA.py` (2 basic charts → 6 rich Plotly charts)
- Added `@st.cache_data` decorator for data loading
- Added 5 KPI metric cards (Total Titles, Movies, TV Shows, Avg Rating, Hit Rate)
- Added 6 interactive Plotly Express charts:
  1. **Pie chart** — Movies vs. TV Shows (donut style)
  2. **Horizontal bar** — Top 10 Genres by count (colour-scaled Reds)
  3. **Spline line** — Content released per year (1990+, Netflix red)
  4. **Histogram** — TMDB vote average distribution with mean line
  5. **Vertical bar** — Top 15 content-producing countries
  6. **Scatter** — Vote Average vs. Popularity coloured by Hit/Flop label
- Added EDA insight callout beneath scatter chart
- Added raw data expander (collapsible, first 50 rows)
- All charts wrapped in defensive column-existence checks

#### `app/pages/2_Recommender.py` (basic selectbox → fully featured page)
- Replaced bare data loading with `@st.cache_data`
- Replaced repeated similarity-matrix computation with `@st.cache_resource` (O(n²) computed once)
- Added sorted movie list for the selectbox
- Added column layout for select + button alignment
- Added styled recommendation cards (dark-themed, red-bordered, showing genre + rating)
- Added defensive guard for unknown/unmatched titles (`recommendations` empty check)
- Added collapsible plain-list output for copy-pasting
- Added "How it works" expander explaining the 4-step algorithm
- Added docstrings to all functions

#### `app/pages/3_ML_Model.py` (basic form → fully featured prediction page)
- Moved `from scipy.sparse import hstack` to top-of-file (was inside button callback)
- Replaced repeated `train_classifier` call with `@st.cache_resource`
- Replaced bare `st.write(accuracy)` with 3 KPI metrics + progress bar
- Replaced raw inputs with a `st.form` (prevents partial re-runs)
- Added input validation (empty description warning)
- Replaced raw `model.predict` call with `predict_hit()` utility from `src.models.predict`
- Added confidence probability metric + progress bar
- Added "Why Random Forest?" expander with comparison table
- Added disclaimer caption

#### `src/data/load_data.py`
- Added module-level docstring
- Added comprehensive NumPy-style docstrings to both functions
- Added `tuple[pd.DataFrame, pd.DataFrame]` return type hint

#### `src/data/clean_data.py`
- **Fixed**: Moved `import ast` from line 29 to top of file
- Added module-level docstring explaining what both functions clean
- Renamed internal `extract_cast` nested function to `_extract_cast` (private convention)
- Changed bare `except:` to `except (ValueError, TypeError, KeyError):` (more specific)
- Added comprehensive docstrings to all functions with Parameters / Returns / Steps sections

#### `src/data/merge_data.py`
- Added module-level docstring
- Added `str()` cast in `preprocess_title` to safely handle non-string input types
- Added comprehensive NumPy-style docstrings with Parameters / Returns sections
- Added `tuple` return type annotation to `prepare_titles`

#### `src/features/build_features.py`
- Added module-level docstring explaining the 4-step feature pipeline
- Added `_safe_str()` private helper to handle list → str and NaN → "" conversion
- **Fixed**: `create_content_feature()` now uses safe coercions for all columns
- Added inline comments documenting what each feature combination represents
- Added comprehensive docstrings to all functions

#### `src/models/train_model.py`
- Added module-level docstring explaining both models and why Random Forest was chosen
- Added comprehensive docstrings with Parameters / Returns sections
- Added explicit `float()` casts to RMSE and accuracy return values
- Reorganised imports alphabetically per PEP 8
- Renamed `prepare_features` docstring to clearly document the sparse matrix output

#### `src/models/predict.py` (was empty → implemented)
- Implemented `predict_hit()` function: builds single-row inference DataFrame, vectorises
  with fitted TF-IDF, stacks with numeric popularity, returns structured prediction dict

#### `src/recommender/recommender.py`
- Added module-level docstring covering the 4-step algorithm + why content-based
- Added `top_k` parameter (default 5) to `recommend()` for configurability
- **Fixed**: Added `matches.empty` guard in `recommend()` — returns `[]` for unknown titles
- Added `fillna('')` before TF-IDF transform in `build_similarity_matrix()`
- Added comprehensive docstrings to both functions

#### `src/sql/schema.sql` (was empty)
- Added full CREATE TABLE statements for `netflix_titles`, `tmdb_movies`, `tmdb_credits`,
  and `content_features` (the processed ML table)
- Added index on `content_features(title_x)` for fast recommender lookups
- All column types and constraints match the actual data schema

#### `src/sql/queries.sql` (was empty)
- Added 8 analytical SQL queries matching the EDA charts:
  content type breakdown, top genres, year trend, top countries, rating distribution,
  hit vs. flop comparison, top titles by popularity, class balance check

---

### 🚀 Performance Improvements

| Improvement | Before | After |
|-------------|--------|-------|
| Similarity matrix rebuild | Every page interaction | Once per session (`@st.cache_resource`) |
| Model training | Every page interaction | Once per session (`@st.cache_resource`) |
| CSV loading | Every page interaction | Once per session (`@st.cache_data`) |

---

### 🔒 Stability Improvements

- All Streamlit pages now have `sys.path.append` to project root — ensuring `src.*` imports
  work regardless of where Streamlit is launched from
- All chart rendering blocks wrapped in column-existence guards — pages won't crash if
  a column is missing from the processed CSV
- All `except:` bare clauses replaced with specific exception tuples

---

### 📦 Dependencies Added

```
plotly>=5.20.0     (was missing — needed for Plotly Express charts)
pyyaml>=6.0.1      (was missing — needed for config.yaml parsing)
seaborn>=0.13.0    (added for completeness; matplotlib backend)
```

All other dependencies (`pandas`, `numpy`, `scikit-learn`, `scipy`, `streamlit`, `matplotlib`)
were already installed in the Python 3.13 environment.
