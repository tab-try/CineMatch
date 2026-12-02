"""Tests for TF-IDF training, cosine similarity ranking, and personalized recommendations."""

from __future__ import annotations

import json
import pandas as pd

from src.preprocessing import preprocess_movies
from src.recommender import (
    get_movie_details,
    recommend_from_favorites,
    recommend_similar,
    train_recommender,
)


def _build_synthetic_catalog() -> pd.DataFrame:
    rows = [
        {
            "movie_id": 1,
            "title": "Deep Space Odyssey",
            "overview": "Astronauts journey across a distant galaxy to save humanity.",
            "genres": json.dumps([{"name": "Science Fiction"}, {"name": "Adventure"}]),
            "keywords": json.dumps([{"name": "space"}, {"name": "astronaut"}, {"name": "wormhole"}]),
            "cast": json.dumps([{"name": "Matthew McConaughey"}, {"name": "Anne Hathaway"}]),
            "crew": json.dumps([{"job": "Director", "name": "Christopher Nolan"}]),
            "release_date": "2014-11-05",
            "vote_average": 8.4,
            "vote_count": 15000,
            "popularity": 95.0,
        },
        {
            "movie_id": 2,
            "title": "Galactic Exodus",
            "overview": "Astronauts travel through a wormhole to another galaxy to save Earth.",
            "genres": json.dumps([{"name": "Science Fiction"}, {"name": "Adventure"}]),
            "keywords": json.dumps([{"name": "space"}, {"name": "wormhole"}, {"name": "cosmos"}]),
            "cast": json.dumps([{"name": "Anne Hathaway"}]),
            "crew": json.dumps([{"job": "Director", "name": "Christopher Nolan"}]),
            "release_date": "2016-06-10",
            "vote_average": 7.9,
            "vote_count": 4000,
            "popularity": 60.0,
        },
        {
            "movie_id": 3,
            "title": "Parisian Bakery Romance",
            "overview": "Two rival pastry chefs fall in love during a summer festival in Paris.",
            "genres": json.dumps([{"name": "Romance"}, {"name": "Comedy"}]),
            "keywords": json.dumps([{"name": "cooking"}, {"name": "paris"}, {"name": "bakery"}]),
            "cast": json.dumps([{"name": "Actor A"}, {"name": "Actor B"}]),
            "crew": json.dumps([{"job": "Director", "name": "Director Romance"}]),
            "release_date": "2019-02-14",
            "vote_average": 7.1,
            "vote_count": 900,
            "popularity": 30.0,
        },
        {
            "movie_id": 4,
            "title": "French Cafe Love Story",
            "overview": "A baker and a violinist fall in love at a cozy Paris cafe.",
            "genres": json.dumps([{"name": "Romance"}, {"name": "Comedy"}]),
            "keywords": json.dumps([{"name": "paris"}, {"name": "love"}, {"name": "cafe"}]),
            "cast": json.dumps([{"name": "Actor A"}]),
            "crew": json.dumps([{"job": "Director", "name": "Director Romance"}]),
            "release_date": "2020-04-01",
            "vote_average": 6.8,
            "vote_count": 500,
            "popularity": 20.0,
        },
        {
            "movie_id": 5,
            "title": "Shadow Detective",
            "overview": "A gritty detective investigates bank heists in a rain-soaked city.",
            "genres": json.dumps([{"name": "Crime"}, {"name": "Thriller"}]),
            "keywords": json.dumps([{"name": "detective"}, {"name": "heist"}]),
            "cast": json.dumps([{"name": "Actor C"}]),
            "crew": json.dumps([{"job": "Director", "name": "Director Crime"}]),
            "release_date": "2012-09-21",
            "vote_average": 7.5,
            "vote_count": 2200,
            "popularity": 42.0,
        },
        {
            "movie_id": 6,
            "title": "Sparse Metadata Film",
            "overview": "",
            "genres": "[]",
            "keywords": "[]",
            "cast": "[]",
            "crew": "[]",
            "release_date": "",
            "vote_average": 0.0,
            "vote_count": 0,
            "popularity": 1.0,
        },
    ]
    return preprocess_movies(pd.DataFrame(rows))


def test_recommend_similar_ranking_and_self_exclusion() -> None:
    df = _build_synthetic_catalog()
    rec = train_recommender(df)

    result = recommend_similar(rec, movie_id=1, top_n=4)
    assert result["found"] is True
    assert result["source_movie"]["movie_id"] == 1

    recs = result["recommendations"]
    assert len(recs) == 4
    rec_ids = [r["movie_id"] for r in recs]
    assert 1 not in rec_ids  # Source movie excluded
    assert rec_ids[0] == 2  # Galactic Exodus is closest to Deep Space Odyssey
    assert recs[0]["similarity_score"] >= recs[1]["similarity_score"] >= recs[2]["similarity_score"]
    assert "Science Fiction" in recs[0]["explanation"]["shared_genres"]


def test_recommend_similar_handles_invalid_and_sparse_ids() -> None:
    df = _build_synthetic_catalog()
    rec = train_recommender(df)

    missing = rec.recommend_similar(movie_id=999999, top_n=5)
    assert missing["found"] is False
    assert missing["recommendations"] == []

    sparse = rec.recommend_similar(movie_id=6, top_n=3)
    assert sparse["found"] is True
    assert sparse["has_limited_metadata"] is True
    assert len(sparse["recommendations"]) == 3


def test_recommend_from_favorites_excludes_saved_and_handles_edge_cases() -> None:
    df = _build_synthetic_catalog()
    rec = train_recommender(df)

    # Empty favorites
    empty_res = recommend_from_favorites(rec, [], top_n=5)
    assert empty_res["valid_seed_count"] == 0
    assert empty_res["recommendations"] == []

    # Invalid IDs only
    invalid_res = recommend_from_favorites(rec, [88888, 99999], top_n=5)
    assert invalid_res["valid_seed_count"] == 0
    assert invalid_res["recommendations"] == []

    # Saving movie 1 (sci-fi) and invalid ID 99999 -> recommends movie 2 first, excludes movie 1
    pers = recommend_from_favorites(rec, [1, 99999], top_n=4)
    assert pers["valid_seed_count"] == 1
    pers_ids = [r["movie_id"] for r in pers["recommendations"]]
    assert 1 not in pers_ids
    assert pers_ids[0] == 2

    # Saving movies 3 & 4 (romance) -> excludes both 3 and 4
    rom_pers = recommend_from_favorites(rec, [3, 4], top_n=4)
    rom_ids = [r["movie_id"] for r in rom_pers["recommendations"]]
    assert 3 not in rom_ids
    assert 4 not in rom_ids
    assert len(rom_ids) == 4


def test_get_movie_details_returns_expected_or_none() -> None:
    df = _build_synthetic_catalog()
    found = get_movie_details(df, 3)
    assert found is not None
    assert found["title"] == "Parisian Bakery Romance"
    assert get_movie_details(df, 404040) is None
