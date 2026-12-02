"""Shared parsing, normalization, and formatting utilities for CineMatch AI."""

from __future__ import annotations

import ast
import json
import re
import unicodedata
from typing import Any


def safe_literal_parse(value: Any, default: Any = None) -> Any:
    """Safely parse a JSON or Python-literal string without ever calling eval()."""
    if default is None:
        default = []
    if value is None:
        return default
    if isinstance(value, (list, dict)):
        return value
    if not isinstance(value, str):
        return default

    stripped = value.strip()
    if not stripped or stripped.lower() in {"nan", "none", "null"}:
        return default

    try:
        return json.loads(stripped)
    except (json.JSONDecodeError, TypeError, ValueError):
        pass

    try:
        parsed = ast.literal_eval(stripped)
        if isinstance(parsed, (list, dict)):
            return parsed
    except (ValueError, SyntaxError, TypeError):
        pass

    return default


def normalize_token(text: str) -> str:
    """Collapse spaces/punctuation in multi-word entity names for TF-IDF tokens."""
    if not isinstance(text, str):
        return ""
    cleaned = unicodedata.normalize("NFKD", text)
    cleaned = "".join(ch for ch in cleaned if not unicodedata.combining(ch))
    cleaned = re.sub(r"[^a-zA-Z0-9]", "", cleaned.lower())
    return cleaned


def normalize_text(text: str) -> str:
    """Clean free-form text for TF-IDF and search matching."""
    if not isinstance(text, str):
        return ""
    cleaned = unicodedata.normalize("NFKD", text)
    cleaned = "".join(ch for ch in cleaned if not unicodedata.combining(ch))
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def normalize_title(title: str) -> str:
    """Normalize a movie title for case-insensitive, punctuation-tolerant matching."""
    if not isinstance(title, str):
        return ""
    cleaned = normalize_text(title).lower()
    cleaned = re.sub(r"[^\w\s]", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def extract_year(release_date: Any) -> int | None:
    """Extract a 4-digit release year from a date string or value."""
    if release_date is None:
        return None
    text = str(release_date).strip()
    if not text or text.lower() in {"nan", "none", "nat"}:
        return None
    match = re.match(r"^(\d{4})", text)
    if not match:
        return None
    year = int(match.group(1))
    if 1880 <= year <= 2100:
        return year
    return None


def format_runtime(runtime: Any) -> str:
    """Format movie runtime in minutes as 'Xh Ym', or 'Unavailable'."""
    try:
        minutes = float(runtime)
        if minutes <= 0 or minutes != minutes:  # NaN check
            return "Unavailable"
        total = int(round(minutes))
        hours, mins = divmod(total, 60)
        if hours > 0:
            return f"{hours}h {mins}m"
        return f"{mins}m"
    except (TypeError, ValueError):
        return "Unavailable"


def format_rating(vote_average: Any, vote_count: Any = None) -> str:
    """Format rating with explicit scale and source."""
    try:
        avg = float(vote_average)
        if avg != avg or avg <= 0:
            return "Not rated"
        count_str = ""
        if vote_count is not None:
            try:
                count = int(float(vote_count))
                if count > 0:
                    count_str = f" ({count:,} votes)"
            except (TypeError, ValueError):
                pass
        return f"{avg:.1f} / 10 TMDB{count_str}"
    except (TypeError, ValueError):
        return "Not rated"


def language_display_name(code: Any) -> str:
    """Map common ISO 639-1 language codes to readable names."""
    if not isinstance(code, str) or not code.strip():
        return "Unavailable"
    iso = code.strip().lower()
    mapping = {
        "en": "English",
        "fr": "French",
        "es": "Spanish",
        "de": "German",
        "ja": "Japanese",
        "ko": "Korean",
        "zh": "Chinese",
        "cn": "Cantonese",
        "hi": "Hindi",
        "it": "Italian",
        "pt": "Portuguese",
        "ru": "Russian",
        "sv": "Swedish",
        "da": "Danish",
        "nl": "Dutch",
        "pl": "Polish",
        "th": "Thai",
        "tr": "Turkish",
        "ar": "Arabic",
    }
    return mapping.get(iso, iso.upper())
