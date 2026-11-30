"""
Automated Verification Test Suite for Movie Ratings Data Pipeline (CinePulse Studio).
Tests ETL deduplication, missing value imputation, outlier removal, PostgreSQL connectivity,
SQL Workbench read-only enforcement, and genre aggregation accuracy.
"""

import os
import sys
import unittest
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.etl_pipeline import normalize_title
from src.database import (
    get_pipeline_audit,
    get_filter_bounds,
    query_filtered_movies,
    query_genre_aggregation,
    query_ratings_for_movies,
    execute_custom_sql,
)


class TestMovieRatingsPipeline(unittest.TestCase):
    def test_title_normalization(self):
        self.assertEqual(normalize_title("  the dark knight  "), "The Dark Knight")
        self.assertEqual(normalize_title("THE GODFATHER PART II"), "The Godfather Part II")
        self.assertEqual(normalize_title("wall-e"), "WALL-E")
        self.assertEqual(normalize_title("spider-man: into the spider-verse"), "Spider-Man: Into the Spider-Verse")

    def test_etl_audit_zero_missing_and_deduplication(self):
        audit = get_pipeline_audit()
        self.assertEqual(audit["clean_movies_rows"], 110)
        self.assertEqual(audit["duplicate_movie_titles_merged"], 18)
        self.assertGreater(audit["ratings_remapped_from_duplicate_titles"], 0)
        for col, count in audit["missing_values_after"].items():
            self.assertEqual(count, 0, f"Column {col} still has missing values")

    def test_postgresql_bounds_and_filtered_query(self):
        bounds = get_filter_bounds()
        self.assertEqual(bounds["min_year"], 1957)
        self.assertEqual(bounds["max_year"], 2024)
        self.assertEqual(len(bounds["genres"]), 18)

        df_all = query_filtered_movies(year_range=(1950, 2025))
        self.assertEqual(len(df_all), 110)
        self.assertFalse(df_all["title"].duplicated().any())

        df_nolan = query_filtered_movies(year_range=(1950, 2025), search_query="Nolan")
        self.assertGreaterEqual(len(df_nolan), 5)

    def test_genre_bridge_aggregation_and_ratings_join(self):
        df_all = query_filtered_movies(year_range=(1950, 2025))
        mids = df_all["movie_id"].tolist()
        df_g = query_genre_aggregation(mids)
        self.assertEqual(len(df_g), 18)
        self.assertTrue((df_g["avg_weighted_score"] >= 1.0).all())

        df_r = query_ratings_for_movies(mids)
        self.assertEqual(len(df_r), 7510)
        self.assertTrue(((df_r["rating"] >= 1.0) & (df_r["rating"] <= 10.0)).all())

    def test_sql_workbench_read_only_security(self):
        df_ok = execute_custom_sql("SELECT movie_id, title, weighted_score FROM movies ORDER BY weighted_score DESC LIMIT 5;")
        self.assertEqual(len(df_ok), 5)

        with self.assertRaises(ValueError):
            execute_custom_sql("DROP TABLE movies;")
        with self.assertRaises(ValueError):
            execute_custom_sql("DELETE FROM ratings WHERE rating < 5;")


if __name__ == "__main__":
    unittest.main(verbosity=2)

# it just runs the test suite when executed directly, providing detailed output for each test case.