"""Tests for data loading, schema handling, and preprocessing pipeline."""

from __future__ import annotations

import json
import pandas as pd
import pytest

from src.data_loader import load_movies, merge_movies_and_credits
from src.poster_service import get_poster_source
from src.preprocessing import preprocess_movies
from src.recommender import train_recommender


def _make_synthetic_movies_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "id": 101,
                "title": "Star Voyager",
                "original_title": "Star Voyager",
                "overview": "A crew explores deep space and alien worlds.",
                "tagline": "Beyond the stars.",
                "genres": json.dumps([{"id": 878, "name": "Science Fiction"}, {"id": 12, "name": "Adventure"}]),
                "keywords": json.dumps([{"id": 1, "name": "space travel"}, {"id": 2, "name": "alien planet"}]),
                "release_date": "2018-05-11",
                "vote_average": 7.8,
                "vote_count": 1200,
                "popularity": 85.4,
                "runtime": 132,
                "original_language": "en",
            },
            {
                # Duplicate movie_id should be deduplicated
                "id": 101,
                "title": "Star Voyager Duplicate",
                "original_title": "Star Voyager Duplicate",
                "overview": "Duplicate row.",
                "tagline": "",
                "genres": "[]",
                "keywords": "[]",
                "release_date": "2018-05-11",
                "vote_average": 5.0,
                "vote_count": 10,
                "popularity": 1.0,
                "runtime": 100,
                "original_language": "en",
            },
            {
                # Missing overview + malformed JSON + missing release_date
                "id": 102,
                "title": "Silent Horizon",
                "original_title": None,
                "overview": None,
                "tagline": None,
                "genres": "{bad json",
                "keywords": "not_a_list",
                "release_date": None,
                "vote_average": None,
                "vote_count": None,
                "popularity": None,
                "runtime": 0,
                "original_language": None,
            },
            {
                # Invalid non-numeric ID row should be dropped safely
                "id": "invalid_id",
                "title": "Broken Entry",
                "overview": "Should be dropped.",
                "genres": "[]",
                "keywords": "[]",
            },
        ]
    )


def _make_synthetic_credits_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "movie_id": 101,
                "title": "Star Voyager",
                "cast": json.dumps([{"name": "Sam Worthington"}, {"name": "Zoe Saldana"}]),
                "crew": json.dumps([{"job": "Producer", "name": "Jon Landau"}, {"job": "Director", "name": "James Cameron"}]),
            },
            {
                "movie_id": 102,
                "title": "Silent Horizon",
                "cast": "malformed_cast",
                "crew": "[{'job': 'Director', 'name': 'Jane Doe'}]",  # Python literal syntax
            },
        ]
    )


def test_merge_and_preprocess_handles_duplicates_nulls_and_malformed_json() -> None:
    movies_raw = _make_synthetic_movies_df()
    credits_raw = _make_synthetic_credits_df()

    merged = merge_movies_and_credits(movies_raw, credits_raw)
    processed = preprocess_movies(merged)

    assert len(processed) == 2
    assert set(processed["movie_id"].tolist()) == {101, 102}

    row_101 = processed[processed["movie_id"] == 101].iloc[0]
    assert row_101["title"] == "Star Voyager"
    assert row_101["genres_list"] == ["Science Fiction", "Adventure"]
    assert row_101["director"] == "James Cameron"
    assert row_101["release_year"] == 2018
    assert "sciencefiction" in row_101["soup"]
    assert "jamescameron" in row_101["soup"]
    assert bool(row_101["has_limited_metadata"]) is False

    row_102 = processed[processed["movie_id"] == 102].iloc[0]
    assert row_102["genres_list"] == []
    assert row_102["cast_list"] == []
    assert row_102["director"] == "Jane Doe"
    assert pd.isna(row_102["release_year"])
    assert bool(row_102["has_limited_metadata"]) is True
    assert row_102["soup"] != ""


def test_preprocess_unexpected_minimal_schema() -> None:
    minimal_df = pd.DataFrame(
        [
            {"id": 500, "title": "Minimal Film"},
            {"id": 501, "title": "   "},  # empty title dropped
        ]
    )
    processed = preprocess_movies(minimal_df)
    assert len(processed) == 1
    assert int(processed.iloc[0]["movie_id"]) == 500
    assert processed.iloc[0]["title"] == "Minimal Film"


def test_demo_mode_loads_trains_and_renders_placeholder_without_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TMDB_API_KEY", raising=False)
    raw_df, meta = load_movies(prefer_full=False, auto_download=False)
    assert meta["is_demo"] is True
    assert meta["dataset_mode"] == "demo"
    assert len(raw_df) >= 20

    processed = preprocess_movies(raw_df)
    assert {"movie_id", "title", "genres_list", "soup"}.issubset(set(processed.columns))

    recommender = train_recommender(processed, dataset_meta=meta)
    assert recommender.num_movies == len(processed)
    assert recommender.num_features > 0

    first_movie = processed.iloc[0].to_dict()
    poster_src, is_live = get_poster_source(first_movie, enable_tmdb_lookup=False)
    assert is_live is False
    assert poster_src.startswith("data:image/svg+xml;base64,")
