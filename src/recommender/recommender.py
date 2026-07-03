"""
src/recommender/recommender.py
-------------------------------
Content-based movie/show recommendation engine.

Algorithm
---------
1. TF-IDF vectorisation: each title's ``content`` field (a concatenation of
   genre, cast, description, and TMDB keywords) is converted into a TF-IDF
   sparse matrix.
2. Cosine similarity: pairwise cosine similarity is computed across all titles,
   producing an (n × n) similarity matrix.
3. Lookup: given a query title, its row in the similarity matrix is retrieved,
   sorted in descending order, and the top-K nearest neighbours (excluding
   itself) are returned.

Why content-based?
------------------
No user interaction data is available; content-based filtering using the
available text metadata is the natural starting point.
"""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def build_similarity_matrix(df):
    """
    Build a cosine-similarity matrix from TF-IDF encoded content features.

    Parameters
    ----------
    df : pd.DataFrame
        Feature DataFrame containing a ``content`` column (str).

    Returns
    -------
    numpy.ndarray
        Square matrix of shape (n_titles, n_titles) with pairwise cosine
        similarity scores in [0, 1].
    """
    tfidf = TfidfVectorizer(stop_words='english')
    tfidf_matrix = tfidf.fit_transform(df['content'].fillna(''))
    similarity_matrix = cosine_similarity(tfidf_matrix)
    return similarity_matrix


def recommend(title: str, df, similarity_matrix, top_k: int = 5) -> list:
    """
    Return the top-K most similar titles to the given query title.

    Parameters
    ----------
    title : str
        The title to find recommendations for (must exist in ``df['title_x']``).
    df : pd.DataFrame
        Feature DataFrame with ``title_x`` and ``content`` columns.
    similarity_matrix : numpy.ndarray
        Pre-computed cosine similarity matrix from ``build_similarity_matrix``.
    top_k : int
        Number of recommendations to return (default: 5).

    Returns
    -------
    list[str]
        Ordered list of recommended title strings (most similar first).
        Returns an empty list if the title is not found in the DataFrame.
    """
    # Locate the row index for the requested title
    matches = df[df['title_x'] == title]
    if matches.empty:
        return []

    idx = matches.index[0]

    # Get similarity scores for this title against all others
    similarity_scores = list(enumerate(similarity_matrix[idx]))

    # Sort by similarity descending; skip index 0 (the title itself)
    similarity_scores = sorted(similarity_scores, key=lambda x: x[1], reverse=True)
    top_movies = similarity_scores[1: top_k + 1]

    # Map indices back to title strings
    recommendations = [df.iloc[i[0]]['title_x'] for i in top_movies]

    return recommendations
