"""
src/data/load_data.py
---------------------
Functions for loading raw CSV datasets into Pandas DataFrames.
"""

import pandas as pd


def load_netflix_data(path: str) -> pd.DataFrame:
    """
    Load the Netflix titles dataset from a CSV file.

    Parameters
    ----------
    path : str
        File path to the Netflix titles CSV.

    Returns
    -------
    pd.DataFrame
        Raw Netflix titles DataFrame.
    """
    return pd.read_csv(path)


def load_tmdb_data(movies_path: str, credits_path: str):
    """
    Load the TMDB movies and credits datasets from CSV files.

    Parameters
    ----------
    movies_path : str
        File path to the TMDB movies CSV.
    credits_path : str
        File path to the TMDB credits CSV.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        A tuple of (movies_df, credits_df).
    """
    movies = pd.read_csv(movies_path)
    credits = pd.read_csv(credits_path)
    return movies, credits