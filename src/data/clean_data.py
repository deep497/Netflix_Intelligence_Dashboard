"""
src/data/clean_data.py
----------------------
Functions for cleaning raw Netflix and TMDB DataFrames.

Netflix cleaning covers: deduplication, missing values, datetime parsing,
numeric duration extraction, and text normalization.

TMDB cleaning covers: JSON column parsing (genres, keywords, cast) and
merging movies with credits.
"""

import ast

import pandas as pd


# ---------------------------------------------------------------------------
# Netflix cleaning
# ---------------------------------------------------------------------------

def clean_netflix_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the raw Netflix titles DataFrame.

    Steps
    -----
    1. Remove duplicate rows.
    2. Fill missing director / cast / country with 'Unknown'.
    3. Parse ``date_added`` as datetime.
    4. Extract the numeric part of ``duration`` (e.g. '90 min' → 90).
    5. Lowercase ``listed_in`` and ``description`` for consistency.

    Parameters
    ----------
    df : pd.DataFrame
        Raw Netflix titles DataFrame.

    Returns
    -------
    pd.DataFrame
        Cleaned Netflix DataFrame.
    """
    df = df.copy()

    # 1. Remove exact duplicates
    df.drop_duplicates(inplace=True)

    # 2. Fill common missing text fields
    df['director'] = df['director'].fillna('Unknown')
    df['cast'] = df['cast'].fillna('Unknown')
    df['country'] = df['country'].fillna('Unknown')

    # 3. Parse date_added — coerce unparseable values to NaT
    df['date_added'] = pd.to_datetime(df['date_added'], errors='coerce')

    # 4. Extract numeric duration (handles "90 min" and "2 Seasons")
    df['duration'] = df['duration'].str.extract(r'(\d+)')
    df['duration'] = pd.to_numeric(df['duration'], errors='coerce')

    # 5. Standardise text for downstream TF-IDF / recommendation
    df['listed_in'] = df['listed_in'].str.lower()
    df['description'] = df['description'].str.lower()

    return df


# ---------------------------------------------------------------------------
# TMDB cleaning helpers
# ---------------------------------------------------------------------------

def convert_json_column(text) -> list:
    """
    Parse a JSON-like string column (e.g. genres, keywords) into a list of
    name strings.

    Parameters
    ----------
    text : str
        JSON-encoded list of dicts, each containing at least a 'name' key.

    Returns
    -------
    list
        List of name strings, or an empty list on any parse failure.
    """
    try:
        return [item['name'] for item in ast.literal_eval(text)]
    except (ValueError, TypeError, KeyError):
        return []


def _extract_cast(text, top_n: int = 5) -> list:
    """
    Parse the cast column JSON string and return the top-N actor names.

    Parameters
    ----------
    text : str
        JSON-encoded list of cast dicts.
    top_n : int
        Number of actors to return (default: 5).

    Returns
    -------
    list
        List of actor name strings.
    """
    try:
        return [item['name'] for item in ast.literal_eval(text)[:top_n]]
    except (ValueError, TypeError, KeyError):
        return []


def clean_tmdb_data(movies: pd.DataFrame, credits: pd.DataFrame) -> pd.DataFrame:
    """
    Merge TMDB movies with credits and clean JSON-encoded columns.

    Steps
    -----
    1. Merge movies and credits on 'title'.
    2. Parse 'genres' and 'keywords' from JSON strings to name lists.
    3. Extract the top-5 cast members from the 'cast' JSON column.

    Parameters
    ----------
    movies : pd.DataFrame
        Raw TMDB movies DataFrame.
    credits : pd.DataFrame
        Raw TMDB credits DataFrame.

    Returns
    -------
    pd.DataFrame
        Cleaned and merged TMDB DataFrame.
    """
    movies = movies.copy()
    credits = credits.copy()

    # Merge on shared 'title' column
    df = movies.merge(credits, on='title')

    # Parse JSON-encoded list-of-dict columns
    df['genres'] = df['genres'].apply(convert_json_column)
    df['keywords'] = df['keywords'].apply(convert_json_column)

    # Extract top-5 cast names
    df['cast'] = df['cast'].apply(_extract_cast)

    return df