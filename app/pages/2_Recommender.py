"""
app/pages/2_Recommender.py
--------------------------
Netflix Intelligence Dashboard — Content-Based Movie Recommender Page

Uses TF-IDF vectorisation + cosine similarity to surface the top-5 most
similar titles for any movie or TV show in the dataset.

Performance notes
-----------------
- The CSV is loaded with @st.cache_data  (runs once per session).
- The similarity matrix is built with @st.cache_resource (computed once
  per session and shared across all users). This avoids re-running the
  expensive O(n²) cosine similarity computation on every interaction.
"""

import os
import sys

# Ensure project root is on the path so that src.* imports resolve correctly
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))

import pandas as pd
import streamlit as st
from src.recommender.recommender import build_similarity_matrix, recommend

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Recommender | Netflix Intelligence Dashboard",
    page_icon="🎯",
    layout="wide",
)

st.title("🎯 Content-Based Movie Recommender")
st.markdown(
    """
    Select any title from the dataset and the recommender will surface the
    **5 most similar** movies or TV shows based on genre, cast, and description.

    > **Algorithm:** TF-IDF vectorisation of content metadata → cosine similarity
    """
)
st.divider()

# ---------------------------------------------------------------------------
# Data & model loading (both cached to avoid repeated computation)
# ---------------------------------------------------------------------------
DATA_PATH = os.path.join(
    os.path.dirname(__file__), "../../data/processed/cleaned_data.csv"
)


@st.cache_data(show_spinner="Loading dataset…")
def load_data(path: str) -> pd.DataFrame:
    """Load and return the cleaned processed DataFrame."""
    return pd.read_csv(path)


@st.cache_resource(show_spinner="Building similarity matrix… (first time only)")
def get_similarity_matrix(_df: pd.DataFrame):
    """
    Build and cache the cosine similarity matrix.

    The leading underscore in ``_df`` prevents Streamlit from attempting
    to hash the DataFrame (which is not hashable as a resource).

    Returns
    -------
    numpy.ndarray
        Square cosine-similarity matrix.
    """
    return build_similarity_matrix(_df)


df = load_data(DATA_PATH)
similarity_matrix = get_similarity_matrix(df)

# ---------------------------------------------------------------------------
# UI — title selector and recommend button
# ---------------------------------------------------------------------------
movie_list = sorted(df['title_x'].dropna().unique().tolist())

col_select, col_btn = st.columns([4, 1])
with col_select:
    selected_movie = st.selectbox(
        "🔍 Select a title to get recommendations for:",
        options=movie_list,
        index=0,
        key="recommender_select",
    )
with col_btn:
    st.write("")   # vertical alignment spacer
    st.write("")
    recommend_clicked = st.button("🎬 Recommend", use_container_width=True)

st.divider()

# ---------------------------------------------------------------------------
# Recommendation output
# ---------------------------------------------------------------------------
if recommend_clicked:
    recommendations = recommend(selected_movie, df, similarity_matrix, top_k=5)

    if not recommendations:
        st.warning(
            f"⚠️ Could not find **'{selected_movie}'** in the similarity index. "
            "Please try another title."
        )
    else:
        st.subheader(f"🍿 Because you liked: *{selected_movie}*")
        st.markdown("Here are the **top 5 most similar titles:**")

        # Display recommendations as styled metric cards
        cols = st.columns(5)
        for i, (col, title) in enumerate(zip(cols, recommendations), start=1):
            with col:
                # Fetch metadata for the recommended title
                row = df[df['title_x'] == title].iloc[0] if not df[df['title_x'] == title].empty else None

                rating = ""
                genre = ""
                if row is not None:
                    rating_val = row.get('vote_average', 0)
                    if pd.notna(rating_val) and float(rating_val) > 0:
                        rating = f"⭐ {float(rating_val):.1f}"
                    genre_val = row.get('listed_in', '')
                    if pd.notna(genre_val):
                        # Show first genre only to keep cards compact
                        genre = str(genre_val).split(',')[0].strip().title()

                st.markdown(
                    f"""
                    <div style='
                        background-color:#1e1e2e;
                        border:1px solid #E50914;
                        border-radius:10px;
                        padding:14px;
                        text-align:center;
                        height:130px;
                    '>
                        <b style="color:#E50914;">#{i}</b><br/>
                        <b>{title}</b><br/>
                        <small>{genre}</small><br/>
                        <span style="color:gold;">{rating}</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        st.divider()

        # Also show as a clean list for copy-pasting
        with st.expander("📋 Recommendations as plain list"):
            for i, title in enumerate(recommendations, start=1):
                st.write(f"{i}. {title}")

# ---------------------------------------------------------------------------
# How it works section
# ---------------------------------------------------------------------------
with st.expander("ℹ️ How does the recommender work?"):
    st.markdown(
        """
        1. **Content field creation**: Genre tags, cast, description, and TMDB
           keywords are concatenated into a single ``content`` string per title.
        2. **TF-IDF vectorisation**: Each title's content is converted into a
           sparse numeric vector. Common words are down-weighted; rare,
           meaningful words are up-weighted.
        3. **Cosine similarity**: Pairwise similarity is computed between all
           title vectors. A score of 1.0 means identical content; 0.0 means
           completely unrelated.
        4. **Top-K retrieval**: The query title's row is sorted in descending
           order and the top-5 nearest neighbours (excluding itself) are returned.
        """
    )