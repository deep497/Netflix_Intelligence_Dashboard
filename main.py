from src.data.load_data import load_netflix_data, load_tmdb_data
from src.data.clean_data import clean_netflix_data, clean_tmdb_data
from src.data.merge_data import prepare_titles, merge_datasets
from src.features.build_features import (
    select_features,
    create_content_feature,
    handle_missing,
    create_target
)
from src.recommender.recommender import build_similarity_matrix, recommend
from src.models.train_model import train_model, train_classifier


def main():
    # -------------------------
    # 1. Load Data
    # -------------------------
    netflix = load_netflix_data("data/raw/netflix_titles.csv")

    movies, credits = load_tmdb_data(
        "data/raw/tmdb_5000_movies.csv",
        "data/raw/tmdb_5000_credits.csv"
    )

    # -------------------------
    # 2. Clean Data
    # -------------------------
    netflix_clean = clean_netflix_data(netflix)
    tmdb_clean = clean_tmdb_data(movies, credits)

    # -------------------------
    # 3. Prepare + Merge
    # -------------------------
    netflix_clean, tmdb_clean = prepare_titles(netflix_clean, tmdb_clean)
    merged_df = merge_datasets(netflix_clean, tmdb_clean)

    # -------------------------
    # 4. Feature Engineering
    # -------------------------
    features_df = select_features(merged_df)
    features_df = create_content_feature(features_df)
    features_df = handle_missing(features_df)
    features_df = create_target(features_df)
    features_df.to_csv("data/processed/cleaned_data.csv", index=False)
    # -------------------------
    # 5. Recommendation System
    # -------------------------
    similarity_matrix = build_similarity_matrix(features_df)

    print("\n🎬 Recommendations for a sample movie:")
    sample_title = features_df['title_x'].iloc[0]
    print(f"\nBecause you watched: {sample_title}")
    print(recommend(sample_title, features_df, similarity_matrix))

    # -------------------------
    # 6. ML Models
    # -------------------------
    # Regression
    model, tfidf_reg, rmse = train_model(features_df)
    print(f"\n📊 Regression RMSE: {rmse}")

    # Classification
    clf, tfidf_clf, acc = train_classifier(features_df)
    print(f"🎯 Classification Accuracy: {acc}")

    # -------------------------
    # Debug / Verification
    # -------------------------
    print("\nFinal Features:")
    print(features_df[['title_x', 'content', 'success', 'hit']].head())

    print("\nMerged Data:")
    print(merged_df[['title_x', 'popularity', 'vote_average']].head())

    print("\nCleaned Netflix Data:")
    print(netflix_clean.head())

    print("\nCleaned TMDB Data:")
    print(tmdb_clean[['title', 'genres', 'cast']].head())


if __name__ == "__main__":
    main()