"""Offline mocked tests for live TMDB API fallback search, details, and recommendations."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
import pytest

from src.preprocessing import preprocess_movies
from src.recommender import train_recommender
from src.tmdb_service import fetch_tmdb_movie_details, search_tmdb_movies


class _FakeResponse:
    def __init__(self, status_code: int, payload: dict[str, Any]) -> None:
        self.status_code = status_code
        self._payload = payload

    def json(self) -> dict[str, Any]:
        return self._payload

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


def test_search_tmdb_movies_disabled_without_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TMDB_API_KEY", raising=False)
    out = search_tmdb_movies("Oppenheimer", api_key="")
    assert out["enabled"] is False
    assert out["results"] == []


def test_search_tmdb_movies_maps_results_and_handles_network_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_get(url: str, params: dict[str, Any], timeout: int) -> _FakeResponse:
        assert "search/movie" in url
        return _FakeResponse(
            200,
            {
                "results": [
                    {
                        "id": 872585,
                        "title": "Oppenheimer",
                        "original_title": "Oppenheimer",
                        "overview": "The story of J. Robert Oppenheimer and the atomic bomb.",
                        "release_date": "2023-07-19",
                        "vote_average": 8.1,
                        "vote_count": 9000,
                        "popularity": 120.5,
                        "original_language": "en",
                        "poster_path": "/oppenheimer.jpg",
                    }
                ]
            },
        )

    monkeypatch.setattr("src.tmdb_service.requests.get", fake_get)
    monkeypatch.setattr("src.tmdb_service._save_poster_cache_entry", lambda k, v: None)

    out = search_tmdb_movies("Oppenheimer", api_key="dummy_key")
    assert out["enabled"] is True
    assert out["error"] is None
    assert len(out["results"]) == 1
    item = out["results"][0]
    assert item["movie_id"] == 872585
    assert item["title"] == "Oppenheimer"
    assert item["release_year"] == 2023
    assert item["is_external_tmdb"] is True
    assert item["poster_url"].endswith("/oppenheimer.jpg")

    def failing_get(*args: Any, **kwargs: Any) -> Any:
        raise ConnectionError("offline")

    monkeypatch.setattr("src.tmdb_service.requests.get", failing_get)
    err_out = search_tmdb_movies("Oppenheimer", api_key="dummy_key")
    assert err_out["enabled"] is True
    assert err_out["results"] == []
    assert "failed" in err_out["error"].lower()


def test_fetch_tmdb_details_and_recommend_against_local_catalog(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_get(url: str, params: dict[str, Any], timeout: int) -> _FakeResponse:
        assert params["append_to_response"] == "credits,keywords"
        return _FakeResponse(
            200,
            {
                "id": 872585,
                "title": "Oppenheimer",
                "original_title": "Oppenheimer",
                "overview": "Physicist J. Robert Oppenheimer leads the Manhattan Project.",
                "tagline": "The world forever changes.",
                "release_date": "2023-07-19",
                "vote_average": 8.1,
                "vote_count": 9000,
                "popularity": 120.5,
                "runtime": 181,
                "original_language": "en",
                "poster_path": "/opp.jpg",
                "genres": [{"name": "Drama"}, {"name": "History"}],
                "keywords": {"keywords": [{"name": "atomic bomb"}, {"name": "biography"}]},
                "credits": {
                    "cast": [{"name": "Cillian Murphy"}, {"name": "Emily Blunt"}],
                    "crew": [{"job": "Director", "name": "Christopher Nolan"}],
                },
            },
        )

    monkeypatch.setattr("src.tmdb_service.requests.get", fake_get)
    monkeypatch.setattr("src.tmdb_service._save_poster_cache_entry", lambda k, v: None)

    details = fetch_tmdb_movie_details(872585, api_key="dummy_key")
    assert details is not None
    assert details["director"] == "Christopher Nolan"
    assert details["cast_list"] == ["Cillian Murphy", "Emily Blunt"]
    assert details["runtime"] == 181
    assert "christophernolan" in details["soup"]

    local_df = preprocess_movies(
        pd.DataFrame(
            [
                {
                    "movie_id": 1,
                    "title": "Inception",
                    "overview": "A thief enters dreams.",
                    "genres": json.dumps([{"name": "Science Fiction"}, {"name": "Drama"}]),
                    "keywords": json.dumps([{"name": "dream"}]),
                    "cast": json.dumps([{"name": "Cillian Murphy"}]),
                    "crew": json.dumps([{"job": "Director", "name": "Christopher Nolan"}]),
                    "release_date": "2010-07-15",
                },
                {
                    "movie_id": 2,
                    "title": "Beach Comedy",
                    "overview": "A lighthearted summer vacation comedy.",
                    "genres": json.dumps([{"name": "Comedy"}]),
                    "keywords": json.dumps([{"name": "vacation"}]),
                    "cast": json.dumps([{"name": "Comic Actor"}]),
                    "crew": json.dumps([{"job": "Director", "name": "Comedy Director"}]),
                    "release_date": "2015-06-01",
                },
            ]
        )
    )
    recommender = train_recommender(local_df)

    rec_res = recommender.recommend_similar_for_movie(details, top_n=2)
    assert rec_res["found"] is True
    assert rec_res["recommendations"][0]["title"] == "Inception"
    assert rec_res["recommendations"][0]["explanation"]["same_director"] is True

    fav_res = recommender.recommend_from_favorites(
        [872585],
        top_n=2,
        external_movies={872585: details},
    )
    assert fav_res["valid_seed_count"] == 1
    assert fav_res["recommendations"][0]["title"] == "Inception"
