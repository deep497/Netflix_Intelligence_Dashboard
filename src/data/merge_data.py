"""
src/data/merge_data.py
----------------------
Utilities for normalising titles and merging the Netflix and TMDB DataFrames
on a cleaned title key.
"""

import pandas as pd


def preprocess_title(title) -> str:
    """
    Normalise a movie/show title for fuzzy matching.

    Converts to lowercase and strips leading/trailing whitespace.
    Returns an empty string for NaN / None values.

    Parameters
    ----------
    title : str or None
        Raw title string.

    Returns
    -------
    str
        Normalised title string.
    """
    if pd.isna(title):
        return ""
    return str(title).lower().strip()


def prepare_titles(
    netflix_df: pd.DataFrame,
    tmdb_df: pd.DataFrame,
) -> tuple:
    """
    Add a ``clean_title`` column to both DataFrames for merging.

    Parameters
    ----------
    netflix_df : pd.DataFrame
        Cleaned Netflix titles DataFrame.
    tmdb_df : pd.DataFrame
        Cleaned TMDB DataFrame.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        Both DataFrames with a normalised ``clean_title`` column added.
    """
    netflix_df = netflix_df.copy()
    tmdb_df = tmdb_df.copy()

    netflix_df['clean_title'] = netflix_df['title'].apply(preprocess_title)
    tmdb_df['clean_title'] = tmdb_df['title'].apply(preprocess_title)

    return netflix_df, tmdb_df


def merge_datasets(
    netflix_df: pd.DataFrame,
    tmdb_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Left-join the Netflix DataFrame with TMDB metadata on ``clean_title``.

    A left join preserves all Netflix titles; TMDB columns will be NaN for
    titles that have no TMDB match.

    Parameters
    ----------
    netflix_df : pd.DataFrame
        Netflix DataFrame with ``clean_title``.
    tmdb_df : pd.DataFrame
        TMDB DataFrame with ``clean_title``.

    Returns
    -------
    pd.DataFrame
        Merged DataFrame containing Netflix rows enriched with TMDB metadata.
    """
    merged = netflix_df.merge(
        tmdb_df,
        on='clean_title',
        how='left',
    )
    return merged