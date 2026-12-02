"""Live TMDB API search and detailed metadata retrieval for out-of-catalog movies."""

from __future__ import annotations

from typing import Any

import requests

import config
from src.poster_service import _save_poster_cache_entry
from src.preprocessing import _build_weighted_soup
from src.utils import extract_year, normalize_text


def _poster_url_from_path(poster_path: Any) -> str | None:
    if isinstance(poster_path, str) and poster_path.strip():
        return f"{config.TMDB_IMAGE_BASE_URL}{poster_path.strip()}"
    return None


def search_tmdb_movies(
    query: str,
    api_key: str | None = None,
    limit: int = 8,
) -> dict[str, Any]:
    """Search TMDB API for movies not present in the local dataset."""
    clean_query = (query or "").strip()
    key = api_key if api_key is not None else config.get_tmdb_api_key()
    if not key:
        return {
            "enabled": False,
            "results": [],
            "error": None,
        }
    if not clean_query:
        return {
            "enabled": True,
            "results": [],
            "error": None,
        }

    try:
        resp = requests.get(
            f"{config.TMDB_API_BASE_URL}/search/movie",
            params={
                "api_key": key,
                "query": clean_query,
                "include_adult": "false",
                "language": "en-US",
                "page": 1,
            },
            timeout=max(config.REQUEST_TIMEOUT_SECONDS, 12),
        )
        resp.raise_for_status()
        payload = resp.json()
    except Exception as exc:
        return {
            "enabled": True,
            "results": [],
            "error": f"TMDB API search failed: {exc}",
        }

    raw_results = payload.get("results", []) or []
    mapped: list[dict[str, Any]] = []
    for item in raw_results[: max(1, int(limit))]:
        if not isinstance(item, dict) or item.get("id") is None:
            continue
        movie_id = int(item["id"])
        poster_url = _poster_url_from_path(item.get("poster_path"))
        if poster_url:
            _save_poster_cache_entry(str(movie_id), poster_url)

        release_date = normalize_text(str(item.get("release_date") or ""))
        title = normalize_text(str(item.get("title") or item.get("original_title") or "Untitled"))
        orig_title = normalize_text(str(item.get("original_title") or title))
        overview = normalize_text(str(item.get("overview") or ""))

        mapped.append(
            {
                "movie_id": movie_id,
                "title": title,
                "original_title": orig_title,
                "overview": overview,
                "tagline": "",
                "genres_list": [],
                "keywords_list": [],
                "cast_list": [],
                "director": "",
                "release_date": release_date,
                "release_year": extract_year(release_date),
                "vote_average": item.get("vote_average"),
                "vote_count": item.get("vote_count") or 0,
                "popularity": item.get("popularity") or 0.0,
                "runtime": None,
                "original_language": str(item.get("original_language") or ""),
                "poster_url": poster_url,
                "is_external_tmdb": True,
                "has_limited_metadata": not bool(overview),
                "soup": overview.lower(),
            }
        )

    return {
        "enabled": True,
        "results": mapped,
        "error": None,
    }


def fetch_tmdb_movie_details(
    movie_id: int,
    api_key: str | None = None,
) -> dict[str, Any] | None:
    """Fetch complete movie details, credits, and keywords from TMDB API."""
    key = api_key if api_key is not None else config.get_tmdb_api_key()
    if not key:
        return None

    try:
        mid = int(movie_id)
    except (TypeError, ValueError):
        return None

    try:
        resp = requests.get(
            f"{config.TMDB_API_BASE_URL}/movie/{mid}",
            params={
                "api_key": key,
                "append_to_response": "credits,keywords",
                "language": "en-US",
            },
            timeout=max(config.REQUEST_TIMEOUT_SECONDS, 15),
        )
        if resp.status_code != 200:
            return None
        data = resp.json()
    except Exception:
        return None

    if not isinstance(data, dict) or data.get("id") is None:
        return None

    title = normalize_text(str(data.get("title") or data.get("original_title") or "Untitled"))
    orig_title = normalize_text(str(data.get("original_title") or title))
    overview = normalize_text(str(data.get("overview") or ""))
    tagline = normalize_text(str(data.get("tagline") or ""))
    release_date = normalize_text(str(data.get("release_date") or ""))

    genres_list = [
        normalize_text(str(g.get("name", "")))
        for g in (data.get("genres") or [])
        if isinstance(g, dict) and g.get("name")
    ]

    kw_block = data.get("keywords") or {}
    kw_items = kw_block.get("keywords") or kw_block.get("results") or []
    keywords_list = [
        normalize_text(str(k.get("name", "")))
        for k in kw_items
        if isinstance(k, dict) and k.get("name")
    ][: config.TOP_KEYWORDS_COUNT]

    credits_block = data.get("credits") or {}
    cast_list = [
        normalize_text(str(c.get("name", "")))
        for c in (credits_block.get("cast") or [])
        if isinstance(c, dict) and c.get("name")
    ][: config.TOP_CAST_COUNT]

    director = ""
    for member in credits_block.get("crew") or []:
        if isinstance(member, dict) and str(member.get("job", "")).strip().lower() == "director":
            name = member.get("name")
            if isinstance(name, str) and name.strip():
                director = normalize_text(name)
                break

    poster_url = _poster_url_from_path(data.get("poster_path"))
    if poster_url:
        _save_poster_cache_entry(str(mid), poster_url)

    soup = _build_weighted_soup(
        genres=genres_list,
        keywords=keywords_list,
        cast=cast_list,
        director=director,
        overview=overview,
        tagline=tagline,
    )
    if not soup:
        soup = title.lower()

    has_limited = (not overview) and (
        len(genres_list) + len(keywords_list) + len(cast_list) + (1 if director else 0) < 2
    )

    return {
        "movie_id": mid,
        "title": title,
        "original_title": orig_title,
        "overview": overview,
        "tagline": tagline,
        "genres_list": genres_list,
        "keywords_list": keywords_list,
        "cast_list": cast_list,
        "director": director,
        "release_date": release_date,
        "release_year": extract_year(release_date),
        "vote_average": data.get("vote_average"),
        "vote_count": int(data.get("vote_count") or 0),
        "popularity": float(data.get("popularity") or 0.0),
        "runtime": data.get("runtime"),
        "original_language": str(data.get("original_language") or ""),
        "poster_url": poster_url,
        "is_external_tmdb": True,
        "has_limited_metadata": has_limited,
        "soup": soup,
    }
