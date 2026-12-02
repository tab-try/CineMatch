"""Case-insensitive partial/fuzzy title search and genre filtering."""

from __future__ import annotations

from difflib import SequenceMatcher
from typing import Any

import pandas as pd

from src.utils import normalize_title


def get_all_genres(movies_df: pd.DataFrame) -> list[str]:
    """Return sorted list of unique genres in the dataset."""
    if movies_df is None or movies_df.empty or "genres_list" not in movies_df.columns:
        return []
    genres: set[str] = set()
    for g_list in movies_df["genres_list"]:
        if isinstance(g_list, list):
            for g in g_list:
                if isinstance(g, str) and g.strip():
                    genres.add(g.strip())
    return sorted(genres)


def filter_movies_by_genre(
    movies_df: pd.DataFrame,
    genre: str | None,
    sort_by: str = "popularity",
    limit: int | None = None,
) -> pd.DataFrame:
    """Filter catalog by genre (simple metadata filter, distinct from ML similarity)."""
    if movies_df is None or movies_df.empty:
        return pd.DataFrame()

    df = movies_df.copy()
    if genre and genre.strip() and genre.strip().lower() != "all genres":
        target = genre.strip().lower()
        mask = df["genres_list"].apply(
            lambda gs: any(str(g).strip().lower() == target for g in (gs or []))
        )
        df = df[mask].copy()

    if sort_by == "rating" and "vote_average" in df.columns:
        df = df.sort_values(
            by=["vote_average", "vote_count"],
            ascending=[False, False],
            na_position="last",
        )
    elif sort_by == "year" and "release_year" in df.columns:
        df = df.sort_values(
            by=["release_year", "popularity"],
            ascending=[False, False],
            na_position="last",
        )
    elif sort_by == "title":
        df = df.sort_values(by="title", ascending=True)
    elif "popularity" in df.columns and df["popularity"].notna().any():
        df = df.sort_values(by="popularity", ascending=False, na_position="last")

    if limit is not None and limit > 0:
        df = df.head(int(limit))
    return df.reset_index(drop=True)


def _score_title_match(query_norm: str, title_norm: str, orig_norm: str) -> tuple[int, float]:
    """Score match tier and tie-break similarity for a movie title.

    Tier 4: exact match
    Tier 3: starts with query
    Tier 2: substring match
    Tier 1: all query tokens appear in title
    Tier 0: fuzzy SequenceMatcher >= 0.58
    """
    candidates = [t for t in (title_norm, orig_norm) if t]
    best_tier = -1
    best_ratio = 0.0

    query_tokens = [tok for tok in query_norm.split() if tok]

    for cand in candidates:
        ratio = SequenceMatcher(None, query_norm, cand).ratio()
        if cand == query_norm:
            tier = 4
        elif cand.startswith(query_norm):
            tier = 3
        elif query_norm in cand:
            tier = 2
        elif query_tokens and all(tok in cand for tok in query_tokens):
            tier = 1
        elif ratio >= 0.70:
            tier = 0
        else:
            tier = -1

        if tier > best_tier or (tier == best_tier and ratio > best_ratio):
            best_tier = tier
            best_ratio = ratio

    return best_tier, best_ratio


def suggest_close_titles(
    movies_df: pd.DataFrame,
    query: str,
    max_suggestions: int = 5,
) -> list[str]:
    """Return close title spelling suggestions for an unmatched query."""
    query_norm = normalize_title(query)
    if not query_norm or movies_df is None or movies_df.empty:
        return []

    scored: list[tuple[float, str]] = []
    for _, row in movies_df.iterrows():
        title = str(row.get("title", ""))
        cand_norm = str(row.get("title_normalized", "") or normalize_title(title))
        if not cand_norm:
            continue
        ratio = SequenceMatcher(None, query_norm, cand_norm).ratio()
        if ratio >= 0.42:
            scored.append((ratio, title))

    scored.sort(key=lambda item: item[0], reverse=True)
    seen: set[str] = set()
    suggestions: list[str] = []
    for _, title in scored:
        if title not in seen:
            seen.add(title)
            suggestions.append(title)
            if len(suggestions) >= max_suggestions:
                break
    return suggestions


def search_movies(
    movies_df: pd.DataFrame,
    query: str = "",
    genre: str | None = None,
    min_year: int | None = None,
    max_year: int | None = None,
    min_rating: float | None = None,
    sort_by: str = "relevance",
    limit: int | None = None,
) -> dict[str, Any]:
    """Search movies by partial/alternate title with optional metadata filters."""
    if movies_df is None or movies_df.empty:
        return {
            "results": pd.DataFrame(),
            "total_matches": 0,
            "match_mode": "empty_catalog",
            "did_you_mean": [],
        }

    filtered = filter_movies_by_genre(movies_df, genre=genre, sort_by="popularity")

    if min_year is not None and "release_year" in filtered.columns:
        filtered = filtered[
            filtered["release_year"].notna() & (filtered["release_year"] >= int(min_year))
        ]
    if max_year is not None and "release_year" in filtered.columns:
        filtered = filtered[
            filtered["release_year"].notna() & (filtered["release_year"] <= int(max_year))
        ]
    if min_rating is not None and float(min_rating) > 0 and "vote_average" in filtered.columns:
        filtered = filtered[
            filtered["vote_average"].notna() & (filtered["vote_average"] >= float(min_rating))
        ]

    query_norm = normalize_title(query)
    if not query_norm:
        if sort_by == "rating" and "vote_average" in filtered.columns:
            filtered = filtered.sort_values(
                by=["vote_average", "vote_count"], ascending=[False, False], na_position="last"
            )
        elif sort_by == "year" and "release_year" in filtered.columns:
            filtered = filtered.sort_values(
                by=["release_year", "popularity"], ascending=[False, False], na_position="last"
            )
        elif sort_by == "title":
            filtered = filtered.sort_values(by="title", ascending=True)
        total = int(len(filtered))
        if limit is not None and limit > 0:
            filtered = filtered.head(int(limit))
        return {
            "results": filtered.reset_index(drop=True),
            "total_matches": total,
            "match_mode": "browse",
            "did_you_mean": [],
        }

    tiers: list[int] = []
    ratios: list[float] = []
    keep_mask: list[bool] = []

    for _, row in filtered.iterrows():
        t_norm = str(row.get("title_normalized", "") or normalize_title(str(row.get("title", ""))))
        o_norm = normalize_title(str(row.get("original_title", "")))
        tier, ratio = _score_title_match(query_norm, t_norm, o_norm)
        tiers.append(tier)
        ratios.append(ratio)
        keep_mask.append(tier >= 0)

    filtered = filtered.copy()
    filtered["_match_tier"] = tiers
    filtered["_match_ratio"] = ratios
    matched = filtered[keep_mask].copy()

    if matched.empty:
        suggestions = suggest_close_titles(movies_df, query)
        return {
            "results": matched.drop(columns=["_match_tier", "_match_ratio"], errors="ignore"),
            "total_matches": 0,
            "match_mode": "no_match",
            "did_you_mean": suggestions,
        }

    # If direct matches exist (tier >= 1), prioritize them over purely fuzzy (tier == 0)
    has_direct = bool((matched["_match_tier"] >= 1).any())
    if has_direct:
        matched = matched[matched["_match_tier"] >= 1].copy()
        match_mode = "direct"
    else:
        match_mode = "fuzzy"

    if sort_by == "rating" and "vote_average" in matched.columns:
        matched = matched.sort_values(
            by=["_match_tier", "vote_average", "_match_ratio"],
            ascending=[False, False, False],
            na_position="last",
        )
    elif sort_by == "year" and "release_year" in matched.columns:
        matched = matched.sort_values(
            by=["_match_tier", "release_year", "_match_ratio"],
            ascending=[False, False, False],
            na_position="last",
        )
    else:
        pop_col = "popularity" if "popularity" in matched.columns else "_match_ratio"
        matched = matched.sort_values(
            by=["_match_tier", "_match_ratio", pop_col],
            ascending=[False, False, False],
            na_position="last",
        )

    matched = matched.drop(columns=["_match_tier", "_match_ratio"], errors="ignore")
    total = int(len(matched))
    if limit is not None and limit > 0:
        matched = matched.head(int(limit))

    return {
        "results": matched.reset_index(drop=True),
        "total_matches": total,
        "match_mode": match_mode,
        "did_you_mean": [],
    }
