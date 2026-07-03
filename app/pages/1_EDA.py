"""
app/pages/1_EDA.py
------------------
Netflix Intelligence Dashboard — Exploratory Data Analysis (EDA) Page

Displays interactive visualisations built with Plotly Express, covering:
  1. Content Type Distribution (Pie chart)
  2. Top 10 Genres by Title Count (Bar chart)
  3. Content Added to Netflix by Year (Line chart)
  4. TMDB Vote Average Distribution (Histogram)
  5. Top 15 Content-Producing Countries (Bar chart)
  6. Vote Average vs. Popularity Scatter (coloured by Hit/Flop)

All data is loaded with @st.cache_data to avoid repeated I/O on every
page interaction.
"""

import os
import sys

# Ensure project root is on the path for src.* imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))

import pandas as pd
import plotly.express as px
import streamlit as st

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="EDA | Netflix Intelligence Dashboard",
    page_icon="📊",
    layout="wide",
)

st.title("📊 Exploratory Data Analysis")
st.markdown(
    "Deep-dive into the Netflix + TMDB dataset with interactive visualisations."
)
st.divider()

# ---------------------------------------------------------------------------
# Data loading — cached so it only reads CSV once per session
# ---------------------------------------------------------------------------
DATA_PATH = os.path.join(
    os.path.dirname(__file__), "../../data/processed/cleaned_data.csv"
)


@st.cache_data(show_spinner="Loading dataset…")
def load_data(path: str) -> pd.DataFrame:
    """Load and return the cleaned processed DataFrame."""
    return pd.read_csv(path)


df = load_data(DATA_PATH)

# ---------------------------------------------------------------------------
# KPI Summary Metrics
# ---------------------------------------------------------------------------
st.subheader("🔢 Dataset Summary")

total = len(df)
movies = int(df['type'].value_counts().get('Movie', 0)) if 'type' in df.columns else 0
shows = int(df['type'].value_counts().get('TV Show', 0)) if 'type' in df.columns else 0
avg_rating = round(float(df['vote_average'].replace(0, pd.NA).dropna().mean()), 2) \
    if 'vote_average' in df.columns else 0.0
hit_pct = round(float(df['hit'].mean() * 100), 1) if 'hit' in df.columns else 0.0

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("🎬 Total Titles", f"{total:,}")
k2.metric("🎥 Movies", f"{movies:,}")
k3.metric("📺 TV Shows", f"{shows:,}")
k4.metric("⭐ Avg TMDB Rating", f"{avg_rating}/10")
k5.metric("🔥 Hit Rate", f"{hit_pct}%")

st.divider()

# ===========================================================================
# Chart 1 — Content Type Distribution (Pie)
# ===========================================================================
st.subheader("🍿 Chart 1 — Content Type Distribution")

if 'type' in df.columns:
    type_counts = df['type'].value_counts().reset_index()
    type_counts.columns = ['Type', 'Count']

    fig1 = px.pie(
        type_counts,
        names='Type',
        values='Count',
        title='Movies vs. TV Shows on Netflix',
        color_discrete_sequence=px.colors.qualitative.Bold,
        hole=0.4,          # Donut style
    )
    fig1.update_traces(textposition='inside', textinfo='percent+label')
    fig1.update_layout(showlegend=True, title_font_size=16)
    st.plotly_chart(fig1, use_container_width=True)
else:
    st.warning("Column 'type' not found in dataset.")

st.divider()

# ===========================================================================
# Chart 2 — Top 10 Genres (Bar)
# ===========================================================================
st.subheader("🎭 Chart 2 — Top 10 Genres by Title Count")

if 'listed_in' in df.columns:
    # Split comma-separated genre tags, explode into individual rows
    genre_series = (
        df['listed_in']
        .dropna()
        .str.split(',')
        .explode()
        .str.strip()
    )
    genre_counts = genre_series.value_counts().head(10).reset_index()
    genre_counts.columns = ['Genre', 'Count']

    fig2 = px.bar(
        genre_counts,
        x='Count',
        y='Genre',
        orientation='h',
        title='Top 10 Genres on Netflix',
        color='Count',
        color_continuous_scale='Reds',
        text='Count',
    )
    fig2.update_traces(textposition='outside')
    fig2.update_layout(
        yaxis=dict(autorange='reversed'),
        title_font_size=16,
        coloraxis_showscale=False,
    )
    st.plotly_chart(fig2, use_container_width=True)
else:
    st.warning("Column 'listed_in' not found in dataset.")

st.divider()

# ===========================================================================
# Chart 3 — Content Added by Year (Line)
# ===========================================================================
st.subheader("📅 Chart 3 — Netflix Content Added by Release Year")

if 'release_year' in df.columns:
    year_counts = (
        df['release_year']
        .dropna()
        .astype(int)
        .value_counts()
        .sort_index()
        .reset_index()
    )
    year_counts.columns = ['Year', 'Titles']

    # Filter to a sensible range for cleaner charts
    year_counts = year_counts[year_counts['Year'] >= 1990]

    fig3 = px.line(
        year_counts,
        x='Year',
        y='Titles',
        title='Number of Titles Released per Year (1990 onwards)',
        markers=True,
        line_shape='spline',
        color_discrete_sequence=['#E50914'],
    )
    fig3.update_layout(
        xaxis_title='Release Year',
        yaxis_title='Number of Titles',
        title_font_size=16,
    )
    st.plotly_chart(fig3, use_container_width=True)
else:
    st.warning("Column 'release_year' not found in dataset.")

st.divider()

# ===========================================================================
# Chart 4 — TMDB Vote Average Distribution (Histogram)
# ===========================================================================
st.subheader("⭐ Chart 4 — TMDB Vote Average Distribution")

if 'vote_average' in df.columns:
    ratings = df['vote_average'][df['vote_average'] > 0].dropna()

    fig4 = px.histogram(
        ratings,
        x=ratings,
        nbins=30,
        title='Distribution of TMDB Vote Averages',
        labels={'x': 'Vote Average (0–10)', 'y': 'Count'},
        color_discrete_sequence=['#E50914'],
    )
    fig4.update_layout(
        xaxis_title='Vote Average',
        yaxis_title='Number of Titles',
        title_font_size=16,
        bargap=0.05,
    )
    # Add vertical line at mean rating
    fig4.add_vline(
        x=float(ratings.mean()),
        line_dash='dash',
        line_color='gold',
        annotation_text=f'Mean: {ratings.mean():.2f}',
        annotation_position='top right',
    )
    st.plotly_chart(fig4, use_container_width=True)
else:
    st.warning("Column 'vote_average' not found in dataset.")

st.divider()

# ===========================================================================
# Chart 5 — Top 15 Content-Producing Countries (Bar)
# ===========================================================================
st.subheader("🌍 Chart 5 — Top 15 Content-Producing Countries")

if 'country' in df.columns:
    country_series = (
        df['country']
        .dropna()
        .str.split(',')
        .explode()
        .str.strip()
        .replace('Unknown', pd.NA)
        .dropna()
    )
    country_counts = country_series.value_counts().head(15).reset_index()
    country_counts.columns = ['Country', 'Count']

    fig5 = px.bar(
        country_counts,
        x='Country',
        y='Count',
        title='Top 15 Countries by Number of Titles',
        color='Count',
        color_continuous_scale='Reds',
        text='Count',
    )
    fig5.update_traces(textposition='outside')
    fig5.update_layout(
        xaxis_tickangle=-40,
        title_font_size=16,
        coloraxis_showscale=False,
    )
    st.plotly_chart(fig5, use_container_width=True)
else:
    st.warning("Column 'country' not found in dataset.")

st.divider()

# ===========================================================================
# Chart 6 — Vote Average vs. Popularity (Scatter, coloured by Hit/Flop)
# ===========================================================================
st.subheader("🔥 Chart 6 — Vote Average vs. Popularity (Hit vs. Flop)")

if {'vote_average', 'popularity', 'hit', 'title_x'}.issubset(df.columns):
    scatter_df = df[
        (df['vote_average'] > 0) & (df['popularity'] > 0)
    ][['title_x', 'vote_average', 'popularity', 'hit']].dropna().copy()

    scatter_df['Label'] = scatter_df['hit'].map({1: 'Hit 🔥', 0: 'Flop ❌'})

    fig6 = px.scatter(
        scatter_df,
        x='vote_average',
        y='popularity',
        color='Label',
        hover_name='title_x',
        title='Vote Average vs. Popularity — Coloured by Hit / Flop',
        labels={
            'vote_average': 'TMDB Vote Average',
            'popularity': 'TMDB Popularity Score',
        },
        color_discrete_map={'Hit 🔥': '#E50914', 'Flop ❌': '#666666'},
        opacity=0.65,
        size_max=10,
    )
    fig6.update_layout(title_font_size=16)
    st.plotly_chart(fig6, use_container_width=True)

    # EDA insight callout
    st.info(
        "💡 **EDA Insight:** Most titles cluster in the 6–8 vote range with "
        "moderate popularity. Hits tend to have higher TMDB popularity scores, "
        "but high popularity alone doesn't guarantee a high rating."
    )
else:
    st.warning("Required columns for scatter plot not found in dataset.")

st.divider()

# ---------------------------------------------------------------------------
# Raw data preview (collapsible)
# ---------------------------------------------------------------------------
with st.expander("🔍 Raw Dataset Preview (first 50 rows)"):
    st.dataframe(df.head(50), use_container_width=True)