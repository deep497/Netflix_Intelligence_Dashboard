"""
app/pages/3_ML_Model.py
------------------------
Netflix Intelligence Dashboard — ML Prediction Page (Hit or Flop)

Trains a Random Forest Classifier on the cleaned dataset and provides an
interactive form where the user can enter a description and popularity
score to predict whether a hypothetical title would be a Hit or a Flop.

Performance notes
-----------------
- The classifier is trained once per session using @st.cache_resource so
  that page interactions do not trigger repeated model training.
- All scipy / sklearn imports are at the top of the file (PEP 8 compliant).
"""

import os
import sys

# Ensure project root is on the path so that src.* imports resolve correctly
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))

import pandas as pd
import streamlit as st
from scipy.sparse import hstack  # noqa: F401 — used in predict_hit utility

from src.models.predict import predict_hit
from src.models.train_model import train_classifier

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="ML Prediction | Netflix Intelligence Dashboard",
    page_icon="🤖",
    layout="wide",
)

st.title("🤖 ML Prediction — Hit or Flop?")
st.markdown(
    """
    Enter a movie / TV show description and a popularity score to let the
    **Random Forest Classifier** decide whether your title would be a
    **🔥 Hit** or a **❌ Flop**.

    > **Model:** Random Forest Classifier · Features: TF-IDF content + TMDB popularity
    """
)
st.divider()

# ---------------------------------------------------------------------------
# Data & model loading (cached — training happens only once per session)
# ---------------------------------------------------------------------------
DATA_PATH = os.path.join(
    os.path.dirname(__file__), "../../data/processed/cleaned_data.csv"
)


@st.cache_data(show_spinner="Loading dataset…")
def load_data(path: str) -> pd.DataFrame:
    """Load and return the cleaned processed DataFrame."""
    return pd.read_csv(path)


@st.cache_resource(show_spinner="Training Random Forest model… (first time only)")
def get_model(_df: pd.DataFrame):
    """
    Train the Random Forest Classifier and return the fitted model and
    TfidfVectorizer.

    The leading underscore prevents Streamlit from trying to hash the
    DataFrame argument (DataFrames are not hashable as resources).

    Returns
    -------
    tuple[RandomForestClassifier, TfidfVectorizer, float]
        (model, tfidf_vectorizer, accuracy)
    """
    return train_classifier(_df)


df = load_data(DATA_PATH)
model, tfidf, accuracy = get_model(df)

# ---------------------------------------------------------------------------
# Model performance banner
# ---------------------------------------------------------------------------
st.subheader("📈 Model Performance")

perf_col1, perf_col2, perf_col3 = st.columns(3)
perf_col1.metric("🎯 Classifier Accuracy", f"{accuracy * 100:.1f}%")
perf_col2.metric("🌳 Algorithm", "Random Forest")
perf_col3.metric("📚 Training Features", "TF-IDF (5 000) + Popularity")

# Accuracy progress bar
st.progress(
    value=accuracy,
    text=f"Model accuracy: {accuracy * 100:.1f}%",
)

st.divider()

# ---------------------------------------------------------------------------
# Prediction form
# ---------------------------------------------------------------------------
st.subheader("🔮 Make a Prediction")

with st.form(key="prediction_form"):
    description = st.text_area(
        "📝 Enter a description of your title:",
        placeholder=(
            "e.g. A gripping thriller about a detective who must solve a series "
            "of murders in a small coastal town before the killer strikes again."
        ),
        height=120,
        key="description_input",
    )

    popularity = st.slider(
        "📊 Estimated Popularity Score (0 = unknown, 100 = viral):",
        min_value=0.0,
        max_value=100.0,
        value=25.0,
        step=0.5,
        key="popularity_slider",
    )

    submitted = st.form_submit_button("🚀 Predict", use_container_width=True)

# ---------------------------------------------------------------------------
# Prediction result
# ---------------------------------------------------------------------------
if submitted:
    # Input validation
    if not description.strip():
        st.warning("⚠️ Please enter a description before predicting.")
    else:
        result = predict_hit(model, tfidf, description.strip(), popularity)

        st.divider()
        st.subheader("🎬 Prediction Result")

        res_col1, res_col2 = st.columns([1, 2])

        with res_col1:
            if result['prediction'] == 1:
                st.success(f"## 🔥 {result['label']}!")
                st.markdown("This title has the hallmarks of a **hit**.")
            else:
                st.error(f"## ❌ {result['label']}")
                st.markdown("This title may struggle to find its audience.")

        with res_col2:
            confidence = result['probability']
            st.metric(
                label="Confidence (Hit probability)",
                value=f"{confidence * 100:.1f}%",
                delta=f"{'Above' if confidence > 0.5 else 'Below'} 50% threshold",
            )
            st.progress(
                value=confidence,
                text=f"Hit probability: {confidence * 100:.1f}%",
            )

        st.divider()
        st.caption(
            "⚠️ This prediction is based on patterns learned from the TMDB 5000 "
            "movies dataset and should be treated as exploratory, not definitive."
        )

# ---------------------------------------------------------------------------
# Model explanation expander
# ---------------------------------------------------------------------------
with st.expander("ℹ️ Why Random Forest?"):
    st.markdown(
        """
        **Random Forest** was chosen as the classifier for several reasons:

        | Reason | Detail |
        |--------|--------|
        | **Mixed features** | Handles sparse TF-IDF vectors + dense numeric columns natively |
        | **No scaling needed** | Tree-based; unaffected by feature magnitude differences |
        | **Robust to noise** | Ensemble of 100 trees averages out individual errors |
        | **Interpretable** | Feature importances can be extracted for explainability |
        | **Strong baseline** | Consistently competitive out-of-the-box |

        The feature matrix combines:
        - **TF-IDF text features** (5 000 dimensions) from the concatenated
          genre, cast, description, and keyword fields.
        - **TMDB Popularity score** (1 numeric dimension).
        """
    )