-- =============================================================================
-- Netflix Intelligence Dashboard — Analytical SQL Queries
-- =============================================================================
-- These queries mirror the EDA questions explored in the Streamlit dashboard.
-- =============================================================================


-- 1. Total content count by type (Movie vs TV Show)
SELECT
    type,
    COUNT(*)                            AS total_titles,
    ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER (), 2) AS pct
FROM netflix_titles
GROUP BY type
ORDER BY total_titles DESC;


-- 2. Top 10 genres by content count
SELECT
    TRIM(genre_name)                    AS genre,
    COUNT(*)                            AS title_count
FROM netflix_titles,
     LATERAL UNNEST(STRING_TO_ARRAY(listed_in, ',')) AS genre_name
GROUP BY genre
ORDER BY title_count DESC
LIMIT 10;


-- 3. Content released per year (trend analysis)
SELECT
    release_year,
    COUNT(*)                            AS titles_released
FROM netflix_titles
WHERE release_year IS NOT NULL
GROUP BY release_year
ORDER BY release_year;


-- 4. Top 15 content-producing countries
SELECT
    TRIM(country_name)                  AS country,
    COUNT(*)                            AS title_count
FROM netflix_titles,
     LATERAL UNNEST(STRING_TO_ARRAY(country, ',')) AS country_name
WHERE country != 'Unknown'
GROUP BY country
ORDER BY title_count DESC
LIMIT 15;


-- 5. Distribution of TMDB vote averages (histogram buckets)
SELECT
    FLOOR(vote_average)                 AS rating_bucket,
    COUNT(*)                            AS title_count
FROM content_features
WHERE vote_average > 0
GROUP BY rating_bucket
ORDER BY rating_bucket;


-- 6. Average TMDB popularity of hits vs. flops
SELECT
    CASE hit WHEN 1 THEN 'Hit' ELSE 'Flop' END  AS category,
    ROUND(AVG(popularity)::NUMERIC, 2)           AS avg_popularity,
    ROUND(AVG(vote_average)::NUMERIC, 2)         AS avg_rating,
    COUNT(*)                                     AS count
FROM content_features
GROUP BY hit
ORDER BY hit DESC;


-- 7. Most popular movies/shows by TMDB popularity
SELECT
    title_x                             AS title,
    popularity,
    vote_average,
    hit
FROM content_features
ORDER BY popularity DESC
LIMIT 20;


-- 8. Class balance check for the classifier
SELECT
    hit,
    COUNT(*)                            AS count,
    ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER (), 2) AS pct
FROM content_features
GROUP BY hit
ORDER BY hit DESC;
