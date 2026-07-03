"""
src/models/predict.py
---------------------
Inference utility used by the Streamlit ML prediction page.

Provides a single ``predict_hit`` function that wraps the fitted
RandomForestClassifier and TfidfVectorizer, accepting raw user inputs and
returning a structured prediction result.
"""

import pandas as pd
from scipy.sparse import hstack


def predict_hit(
    model,
    tfidf,
    description: str,
    popularity: float,
) -> dict:
    """
    Predict whether a movie/show will be a hit or a flop.

    Parameters
    ----------
    model : RandomForestClassifier
        Fitted classifier returned by ``train_classifier``.
    tfidf : TfidfVectorizer
        Fitted vectoriser returned by ``train_classifier``.
    description : str
        Free-text description of the movie/show (used as the content signal).
    popularity : float
        Numeric popularity score (0–100 scale used in the slider).

    Returns
    -------
    dict with keys:
        - ``label``       : str  — 'HIT' or 'FLOP'
        - ``prediction``  : int  — 1 (hit) or 0 (flop)
        - ``probability`` : float — confidence of the positive (hit) class
    """
    # Build a single-row DataFrame matching the training schema
    input_df = pd.DataFrame({
        'content': [description],
        'popularity': [popularity],
    })

    # Vectorise the text content using the fitted TF-IDF vocabulary
    text_features = tfidf.transform(input_df['content'])

    # Stack text features with the numeric popularity value
    X = hstack([text_features, input_df[['popularity']].values])

    prediction = int(model.predict(X)[0])

    # Get probability for the positive (hit) class
    proba = model.predict_proba(X)[0]
    hit_probability = float(proba[1]) if len(proba) > 1 else float(proba[0])

    return {
        'label': 'HIT' if prediction == 1 else 'FLOP',
        'prediction': prediction,
        'probability': hit_probability,
    }
