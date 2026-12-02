"""Data cleaning, JSON metadata parsing, and weighted feature engineering."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

import config
from src.utils import (
    extract_year,
    normalize_text,
    normalize_title,
    normalize_token,
    safe_literal_parse,
)


def _extract_names_from_json_list(
    raw_value: Any,
    limit: int | None = None,
    key: str = "name",
) -> list[str]:
    """Extract clean string names from a TMDB-formatted JSON list column."""
    parsed = safe_literal_parse(raw_value, default=[])
    if not isinstance(parsed, list):
        return []
    names: list[str] = []
    seen: set[str] = set()
    for item in parsed:
        if isinstance(item, dict):
            val = item.get(key)
        elif isinstance(item, str):
            val = item
        else:
            val = None
        if isinstance(val, str):
            cleaned = normalize_text(val)
            if cleaned and cleaned.lower() not in seen:
                seen.add(cleaned.lower())
                names.append(cleaned)
                if limit is not None and len(names) >= limit:
                    break
    return names


def _extract_director(raw_crew: Any) -> str:
    """Extract the primary director name from a TMDB crew JSON list."""
    parsed = safe_literal_parse(raw_crew, default=[])
    if not isinstance(parsed, list):
        return ""
    for member in parsed:
        if isinstance(member, dict):
            job = str(member.get("job", "")).strip().lower()
            if job == "director":
                name = member.get("name")
                if isinstance(name, str):
                    return normalize_text(name)
    return ""


def _build_weighted_soup(
    genres: list[str],
    keywords: list[str],
    cast: list[str],
    director: str,
    overview: str,
    tagline: str = "",
) -> str:
    """Build a weighted text representation for TF-IDF vectorization."""
    weights = config.FEATURE_WEIGHTS
    parts: list[str] = []

    genre_tokens = [normalize_token(g) for g in genres if normalize_token(g)]
    if genre_tokens:
        parts.extend(genre_tokens * weights.get("genres", 3))

    keyword_tokens = [normalize_token(k) for k in keywords if normalize_token(k)]
    if keyword_tokens:
        parts.extend(keyword_tokens * weights.get("keywords", 2))

    director_token = normalize_token(director)
    if director_token:
        parts.extend([director_token] * weights.get("director", 3))

    cast_tokens = [normalize_token(c) for c in cast if normalize_token(c)]
    if cast_tokens:
        parts.extend(cast_tokens * weights.get("cast", 2))

    overview_clean = normalize_text(overview)
    tagline_clean = normalize_text(tagline)
    text_block = " ".join(t for t in (overview_clean, tagline_clean) if t)
    if text_block:
        for _ in range(weights.get("overview", 1)):
            parts.append(text_block)

    soup = " ".join(parts).strip()
    return soup


def preprocess_movies(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw movie metadata and engineer TF-IDF text features.

    Handles missing descriptions, duplicate IDs, malformed JSON cells,
    null values, and unexpected schemas gracefully.
    """
    if raw_df is None or raw_df.empty:
        return pd.DataFrame(
            columns=[
                "movie_id",
                "title",
                "original_title",
                "overview",
                "tagline",
                "genres_list",
                "keywords_list",
                "cast_list",
                "director",
                "genres_json",
                "keywords_json",
                "cast_json",
                "release_date",
                "release_year",
                "vote_average",
                "vote_count",
                "popularity",
                "runtime",
                "original_language",
                "title_normalized",
                "soup",
                "has_limited_metadata",
            ]
        )

    df = raw_df.copy()

    # Standardize movie_id
    if "movie_id" not in df.columns and "id" in df.columns:
        df = df.rename(columns={"id": "movie_id"})
    df["movie_id"] = pd.to_numeric(df.get("movie_id"), errors="coerce")
    df = df.dropna(subset=["movie_id"]).copy()
    df["movie_id"] = df["movie_id"].astype(int)

    # Ensure title exists and is non-empty
    if "title" not in df.columns:
        if "original_title" in df.columns:
            df["title"] = df["original_title"]
        else:
            df["title"] = ""

    df["title"] = df["title"].fillna("").astype(str).map(normalize_text)
    df = df[df["title"] != ""].copy()
    df = df.drop_duplicates(subset=["movie_id"], keep="first").reset_index(drop=True)

    # Optional text fields
    for col in ("original_title", "overview", "tagline", "release_date", "original_language"):
        if col not in df.columns:
            df[col] = ""
        df[col] = df[col].fillna("").astype(str).map(normalize_text)

    df.loc[df["original_title"] == "", "original_title"] = df["title"]

    # Numeric metadata fields
    for num_col in ("vote_average", "vote_count", "popularity", "runtime"):
        if num_col not in df.columns:
            df[num_col] = float("nan")
        df[num_col] = pd.to_numeric(df[num_col], errors="coerce")

    df["vote_count"] = df["vote_count"].fillna(0).astype(int)

    # Ensure JSON-like columns exist
    for json_col in ("genres", "keywords", "cast", "crew"):
        if json_col not in df.columns:
            df[json_col] = "[]"

    df["genres_list"] = df["genres"].apply(
        lambda val: _extract_names_from_json_list(val)
    )
    df["keywords_list"] = df["keywords"].apply(
        lambda val: _extract_names_from_json_list(val, limit=config.TOP_KEYWORDS_COUNT)
    )
    df["cast_list"] = df["cast"].apply(
        lambda val: _extract_names_from_json_list(val, limit=config.TOP_CAST_COUNT)
    )
    df["director"] = df["crew"].apply(_extract_director)

    df["genres_json"] = df["genres_list"].apply(json.dumps)
    df["keywords_json"] = df["keywords_list"].apply(json.dumps)
    df["cast_json"] = df["cast_list"].apply(json.dumps)

    df["release_year"] = df["release_date"].apply(extract_year)
    df["title_normalized"] = df["title"].apply(normalize_title)

    df["soup"] = [
        _build_weighted_soup(
            genres=g,
            keywords=k,
            cast=c,
            director=d,
            overview=ov,
            tagline=tg,
        )
        for g, k, c, d, ov, tg in zip(
            df["genres_list"],
            df["keywords_list"],
            df["cast_list"],
            df["director"],
            df["overview"],
            df["tagline"],
        )
    ]

    # Fallback if a movie has completely empty soup so TF-IDF never produces an unexpected blank row
    empty_soup_mask = df["soup"] == ""
    df.loc[empty_soup_mask, "soup"] = df.loc[empty_soup_mask, "title_normalized"]

    df["has_limited_metadata"] = [
        (not ov) and (len(g) + len(k) + len(c) + (1 if d else 0) < 2)
        for ov, g, k, c, d in zip(
            df["overview"],
            df["genres_list"],
            df["keywords_list"],
            df["cast_list"],
            df["director"],
        )
    ]

    columns_order = [
        "movie_id",
        "title",
        "original_title",
        "overview",
        "tagline",
        "genres_list",
        "keywords_list",
        "cast_list",
        "director",
        "genres_json",
        "keywords_json",
        "cast_json",
        "release_date",
        "release_year",
        "vote_average",
        "vote_count",
        "popularity",
        "runtime",
        "original_language",
        "title_normalized",
        "soup",
        "has_limited_metadata",
    ]
    return df[columns_order].reset_index(drop=True)


def save_processed_movies(
    df: pd.DataFrame,
    dataset_meta: dict[str, Any],
    parquet_path: Path | None = None,
    meta_path: Path | None = None,
) -> Path:
    """Persist processed dataset to Parquet (or CSV fallback) plus metadata JSON."""
    config.ensure_directories()
    target_parquet = parquet_path or config.PROCESSED_MOVIES_PATH
    target_meta = meta_path or config.DATASET_META_PATH

    serializable = df.drop(columns=["genres_list", "keywords_list", "cast_list"], errors="ignore")
    try:
        serializable.to_parquet(target_parquet, index=False)
        saved_path = target_parquet
    except Exception:
        csv_fallback = target_parquet.with_suffix(".csv")
        serializable.to_csv(csv_fallback, index=False)
        saved_path = csv_fallback

    meta_payload = {
        **dataset_meta,
        "processed_movie_count": int(len(df)),
        "processed_path": str(saved_path),
    }
    target_meta.write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")
    return saved_path


def load_processed_movies(
    parquet_path: Path | None = None,
    meta_path: Path | None = None,
) -> tuple[pd.DataFrame | None, dict[str, Any]]:
    """Load preprocessed movies from disk and restore list columns."""
    target_parquet = parquet_path or config.PROCESSED_MOVIES_PATH
    target_csv = target_parquet.with_suffix(".csv")
    target_meta = meta_path or config.DATASET_META_PATH

    df: pd.DataFrame | None = None
    if target_parquet.exists():
        df = pd.read_parquet(target_parquet)
    elif target_csv.exists():
        df = pd.read_csv(target_csv)

    if df is None:
        return None, {}

    df["genres_list"] = df["genres_json"].apply(lambda s: safe_literal_parse(s, []))
    df["keywords_list"] = df["keywords_json"].apply(lambda s: safe_literal_parse(s, []))
    df["cast_list"] = df["cast_json"].apply(lambda s: safe_literal_parse(s, []))

    meta: dict[str, Any] = {}
    if target_meta.exists():
        try:
            meta = json.loads(target_meta.read_text(encoding="utf-8"))
        except Exception:
            meta = {}
    return df, meta
