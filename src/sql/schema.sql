-- =============================================================================
-- Netflix Intelligence Dashboard — Database Schema
-- =============================================================================
-- This schema represents the cleaned and merged dataset that would be stored
-- in a relational database in a production deployment.
-- =============================================================================

-- Netflix titles table (sourced from netflix_titles.csv)
CREATE TABLE IF NOT EXISTS netflix_titles (
    show_id       VARCHAR(20)  PRIMARY KEY,
    type          VARCHAR(10)  NOT NULL,           -- 'Movie' or 'TV Show'
    title         VARCHAR(300) NOT NULL,
    director      VARCHAR(300),
    cast          TEXT,
    country       VARCHAR(200),
    date_added    DATE,
    release_year  SMALLINT,
    rating        VARCHAR(20),                      -- e.g. 'PG-13', 'TV-MA'
    duration      SMALLINT,                         -- minutes for movies, seasons for shows
    listed_in     VARCHAR(300),                     -- genre tags
    description   TEXT
);

-- TMDB movies metadata table (sourced from tmdb_5000_movies.csv)
CREATE TABLE IF NOT EXISTS tmdb_movies (
    id            INTEGER      PRIMARY KEY,
    title         VARCHAR(300) NOT NULL,
    clean_title   VARCHAR(300) NOT NULL,            -- normalised for joining
    genres        TEXT,                             -- JSON array of genre names
    keywords      TEXT,                             -- JSON array of keyword names
    popularity    NUMERIC(10, 4),
    vote_average  NUMERIC(4, 2),
    vote_count    INTEGER,
    budget        BIGINT,
    revenue       BIGINT,
    runtime       SMALLINT,
    overview      TEXT
);

-- TMDB credits table (sourced from tmdb_5000_credits.csv)
CREATE TABLE IF NOT EXISTS tmdb_credits (
    movie_id      INTEGER      REFERENCES tmdb_movies(id),
    title         VARCHAR(300),
    cast          TEXT,                             -- JSON array of cast objects
    crew          TEXT                              -- JSON array of crew objects
);

-- Merged feature table (output of main.py pipeline — cleaned_data.csv)
CREATE TABLE IF NOT EXISTS content_features (
    id            SERIAL       PRIMARY KEY,
    title_x       VARCHAR(300) NOT NULL,            -- Netflix title
    listed_in     VARCHAR(300),
    cast_x        TEXT,
    description   TEXT,
    genres        TEXT,
    popularity    NUMERIC(10, 4),
    vote_average  NUMERIC(4, 2),
    vote_count    INTEGER,
    content       TEXT,                             -- concatenated TF-IDF input
    success       NUMERIC(15, 4),                  -- regression target
    hit           SMALLINT     CHECK (hit IN (0,1)) -- classification target
);

-- Index for fast title lookups (used by recommender)
CREATE INDEX IF NOT EXISTS idx_content_features_title
    ON content_features (title_x);
