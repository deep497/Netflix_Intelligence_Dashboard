"""
src/models/train_model.py
--------------------------
Model training functions for the Netflix Intelligence Dashboard.

Two models are trained on the same feature matrix (TF-IDF content + popularity):

1. ``train_model``      — Random Forest *Regressor* predicting the 'success' score.
2. ``train_classifier`` — Random Forest *Classifier* predicting hit (1) vs. flop (0).

Why Random Forest?
------------------
- Handles mixed feature types (sparse TF-IDF + numeric popularity) well.
- Robust to outliers and noisy labels.
- Provides feature importances for interpretability.
- No feature scaling required (tree-based method).
- Consistently strong baseline performance out-of-the-box.
"""

import numpy as np
from scipy.sparse import hstack
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, mean_squared_error
from sklearn.model_selection import train_test_split


# ---------------------------------------------------------------------------
# Shared feature preparation
# ---------------------------------------------------------------------------

def prepare_features(df):
    """
    Build the feature matrix X by combining TF-IDF text features with the
    numeric popularity column.

    Parameters
    ----------
    df : pd.DataFrame
        Feature DataFrame containing ``content`` (str) and ``popularity`` (float).

    Returns
    -------
    tuple[scipy.sparse.csr_matrix, TfidfVectorizer]
        - X : sparse feature matrix of shape (n_samples, 5001)
        - tfidf : fitted TfidfVectorizer instance (needed for inference)
    """
    # TF-IDF on the combined content string (max 5 000 features)
    tfidf = TfidfVectorizer(max_features=5000, stop_words='english')
    text_features = tfidf.fit_transform(df['content'])

    # Numeric feature: TMDB popularity score
    numeric = df[['popularity']].values

    # Horizontally stack sparse text matrix + dense numeric array
    X = hstack([text_features, numeric])

    return X, tfidf


# ---------------------------------------------------------------------------
# Regression model
# ---------------------------------------------------------------------------

def train_model(df):
    """
    Train a Random Forest Regressor to predict the weighted success score
    (vote_average × vote_count).

    Parameters
    ----------
    df : pd.DataFrame
        Feature DataFrame with ``content``, ``popularity``, and ``success`` columns.

    Returns
    -------
    tuple[RandomForestRegressor, TfidfVectorizer, float]
        - model : fitted regressor
        - tfidf : fitted TfidfVectorizer for inference
        - rmse  : Root Mean Squared Error on the held-out test set
    """
    X, tfidf = prepare_features(df)
    y = df['success']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))

    return model, tfidf, rmse


# ---------------------------------------------------------------------------
# Classification model
# ---------------------------------------------------------------------------

def train_classifier(df):
    """
    Train a Random Forest Classifier to predict hit (1) vs. flop (0).

    The binary label is derived from whether a title's success score exceeds
    the dataset median.

    Parameters
    ----------
    df : pd.DataFrame
        Feature DataFrame with ``content``, ``popularity``, and ``hit`` columns.

    Returns
    -------
    tuple[RandomForestClassifier, TfidfVectorizer, float]
        - model    : fitted classifier
        - tfidf    : fitted TfidfVectorizer for inference
        - accuracy : accuracy score (0.0–1.0) on the held-out test set
    """
    X, tfidf = prepare_features(df)
    y = df['hit']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    accuracy = float(accuracy_score(y_test, y_pred))

    return model, tfidf, accuracy