import pandas as pd


def select_features(df: pd.DataFrame) -> pd.DataFrame:
    return df[[
        'title_x',
        'listed_in',
        'cast_x',
        'description',
        'genres',
        'popularity',
        'vote_average',
        'vote_count',
        'release_year'
    ]].copy()

def create_content_feature(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Convert list columns to string
    df['genres'] = df['genres'].apply(lambda x: " ".join(x) if isinstance(x, list) else "")
    
    # Combine features
    df['content'] = (
        df['listed_in'] + " " +
        df['cast_x'] + " " +
        df['description'] + " " +
        df['genres']
    )

    return df

def handle_missing(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df['content'] = df['content'].fillna('')
    df['popularity'] = df['popularity'].fillna(0)
    df['vote_average'] = df['vote_average'].fillna(0)
    df['vote_count'] = df['vote_count'].fillna(0)

    return df

def create_target(df):
    df = df.copy()

    # Regression target
    df['success'] = df['vote_average'] * df['vote_count']

    # Classification target (NEW)
    df['hit'] = (df['success'] > df['success'].median()).astype(int)

    return df