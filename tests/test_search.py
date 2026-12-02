"""Tests for title search, fuzzy suggestions, and genre/metadata filtering."""

from __future__ import annotations

import json
import pandas as pd

from src.preprocessing import preprocess_movies
from src.search import filter_movies_by_genre, search_movies


def _make_search_df() -> pd.DataFrame:
    rows = [
        {
            "movie_id": 10,
            "title": "Avatar",
            "overview": "Pandora alien world.",
            "genres": json.dumps([{"name": "Action"}, {"name": "Science Fiction"}]),
            "release_date": "2009-12-10",
            "vote_average": 7.2,
            "vote_count": 11800,
            "popularity": 150.0,
        },
        {
            "movie_id": 11,
            "title": "The Dark Knight",
            "overview": "Batman faces the Joker in Gotham.",
            "genres": json.dumps([{"name": "Action"}, {"name": "Crime"}, {"name": "Drama"}]),
            "release_date": "2008-07-16",
            "vote_average": 8.2,
            "vote_count": 12000,
            "popularity": 187.0,
        },
        {
            "movie_id": 12,
            "title": "Inception",
            "overview": "Dream sharing heist.",
            "genres": json.dumps([{"name": "Action"}, {"name": "Science Fiction"}]),
            "release_date": "2010-07-15",
            "vote_average": 8.1,
            "vote_count": 13700,
            "popularity": 167.0,
        },
        {
            "movie_id": 13,
            "title": "Toy Story",
            "overview": "Toys come to life.",
            "genres": json.dumps([{"name": "Animation"}, {"name": "Comedy"}]),
            "release_date": "1995-10-30",
            "vote_average": 7.7,
            "vote_count": 5200,
            "popularity": 73.0,
        },
    ]
    return preprocess_movies(pd.DataFrame(rows))


def test_case_insensitive_partial_and_exact_title_search() -> None:
    df = _make_search_df()

    res_exact = search_movies(df, "avatar")
    assert res_exact["total_matches"] == 1
    assert res_exact["results"].iloc[0]["title"] == "Avatar"
    assert res_exact["match_mode"] == "direct"

    res_partial = search_movies(df, "dark")
    assert res_partial["total_matches"] == 1
    assert res_partial["results"].iloc[0]["title"] == "The Dark Knight"


def test_fuzzy_and_no_match_suggestions() -> None:
    df = _make_search_df()

    res_typo = search_movies(df, "Incepton")
    assert res_typo["total_matches"] >= 1
    assert res_typo["results"].iloc[0]["title"] == "Inception"

    res_none = search_movies(df, "zzzzqqqxxx123")
    assert res_none["total_matches"] == 0
    assert res_none["match_mode"] == "no_match"


def test_genre_year_and_rating_filters() -> None:
    df = _make_search_df()

    scifi = filter_movies_by_genre(df, "Science Fiction")
    assert set(scifi["title"].tolist()) == {"Avatar", "Inception"}

    filtered = search_movies(
        df,
        query="",
        genre="Action",
        min_year=2009,
        max_year=2012,
        min_rating=8.0,
    )
    assert filtered["total_matches"] == 1
    assert filtered["results"].iloc[0]["title"] == "Inception"
