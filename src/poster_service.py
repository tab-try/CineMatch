"""Optional TMDB poster lookup with parallel prefetching and monochrome SVG placeholders."""

from __future__ import annotations

import base64
import html
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import requests

import config

# Monochrome black / charcoal / silver palettes for offline SVG placeholders
_PALETTES: list[tuple[str, str, str]] = [
    ("#09090B", "#18181B", "#E4E4E7"),
    ("#0A0A0A", "#262626", "#F5F5F5"),
    ("#111113", "#27272A", "#D4D4D8"),
    ("#050505", "#1F1F23", "#FFFFFF"),
    ("#0D0D0F", "#222226", "#E5E5E5"),
    ("#141416", "#2E2E32", "#F4F4F5"),
]

_CACHE_LOCK = threading.Lock()
_MEMORY_CACHE: dict[str, str] = {}
_MEMORY_CACHE_LOADED = False


def _load_poster_cache(cache_path: Path | None = None) -> dict[str, str]:
    global _MEMORY_CACHE_LOADED
    target = cache_path or config.POSTER_CACHE_DIR
    with _CACHE_LOCK:
        if cache_path is None and _MEMORY_CACHE_LOADED:
            return dict(_MEMORY_CACHE)
        if not target.exists():
            if cache_path is None:
                _MEMORY_CACHE_LOADED = True
            return {}
        try:
            data = json.loads(target.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                cleaned = {str(k): str(v) for k, v in data.items() if isinstance(v, str)}
                if cache_path is None:
                    _MEMORY_CACHE.update(cleaned)
                    _MEMORY_CACHE_LOADED = True
                return cleaned
        except Exception:
            pass
        return {}


def _save_poster_cache_entry(
    movie_key: str,
    poster_url: str,
    cache_path: Path | None = None,
) -> None:
    target = cache_path or config.POSTER_CACHE_DIR
    with _CACHE_LOCK:
        if cache_path is None:
            _MEMORY_CACHE[movie_key] = poster_url
        try:
            existing: dict[str, str] = {}
            if target.exists():
                raw = json.loads(target.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    existing = {str(k): str(v) for k, v in raw.items() if isinstance(v, str)}
            existing[movie_key] = poster_url
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(existing, indent=2), encoding="utf-8")
        except Exception:
            pass


def fetch_tmdb_poster_url(
    movie_id: int,
    api_key: str | None = None,
    cache_path: Path | None = None,
) -> str | None:
    """Fetch TMDB poster URL if user configured a TMDB_API_KEY, using local cache."""
    key = api_key if api_key is not None else config.get_tmdb_api_key()
    if not key:
        return None

    cache_key = str(int(movie_id))
    cache = _load_poster_cache(cache_path)
    if cache_key in cache:
        cached_val = cache[cache_key]
        return cached_val or None

    url = f"{config.TMDB_API_BASE_URL}/movie/{int(movie_id)}"
    try:
        resp = requests.get(
            url,
            params={"api_key": key},
            timeout=min(config.REQUEST_TIMEOUT_SECONDS, 3),
        )
        if resp.status_code == 200:
            data = resp.json()
            poster_path = data.get("poster_path")
            if isinstance(poster_path, str) and poster_path.strip():
                full_url = f"{config.TMDB_IMAGE_BASE_URL}{poster_path.strip()}"
                _save_poster_cache_entry(cache_key, full_url, cache_path)
                return full_url
        _save_poster_cache_entry(cache_key, "", cache_path)
    except Exception:
        return None
    return None


def prefetch_posters(
    movies: list[dict[str, Any]],
    enable_tmdb_lookup: bool = True,
    max_workers: int = 8,
) -> None:
    """Concurrently warm the local poster cache for a grid of movies."""
    if not enable_tmdb_lookup or not movies:
        return
    api_key = config.get_tmdb_api_key()
    if not api_key:
        return

    cache = _load_poster_cache()
    missing_ids = [
        int(m["movie_id"])
        for m in movies
        if str(int(m["movie_id"])) not in cache
    ]
    if not missing_ids:
        return

    with ThreadPoolExecutor(max_workers=min(max_workers, len(missing_ids))) as pool:
        list(pool.map(lambda mid: fetch_tmdb_poster_url(mid, api_key=api_key), missing_ids))


def _wrap_title_lines(title: str, max_chars: int = 18, max_lines: int = 3) -> list[str]:
    words = (title or "Untitled").split()
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                lines.append(current)
            current = word[:max_chars]
            if len(lines) >= max_lines - 1:
                break
    if current and len(lines) < max_lines:
        lines.append(current)
    if not lines:
        lines = ["Untitled"]
    if len(words) > sum(len(line.split()) for line in lines):
        lines[-1] = lines[-1][: max(1, max_chars - 1)] + "…"
    return lines


def build_poster_placeholder_svg_data_uri(
    movie_id: int,
    title: str,
    genres: list[str] | None = None,
    release_year: Any = None,
) -> str:
    """Generate a high-contrast monochrome SVG poster placeholder data URI."""
    palette = _PALETTES[abs(int(movie_id)) % len(_PALETTES)]
    bg_start, bg_end, accent = palette

    lines = _wrap_title_lines(title)
    y_start = 155 - (len(lines) - 1) * 14
    title_svg = "\n".join(
        f'<text x="150" y="{y_start + i * 28}" text-anchor="middle" '
        f'fill="#FFFFFF" font-family="Inter, Segoe UI, Arial, sans-serif" '
        f'font-size="21" font-weight="700">{html.escape(line)}</text>'
        for i, line in enumerate(lines)
    )

    genre_text = " • ".join((genres or [])[:2]) or "Cinema"
    year_text = ""
    try:
        if release_year is not None and release_year == release_year:
            year_text = str(int(release_year))
    except (TypeError, ValueError):
        year_text = ""

    meta_line = f"{year_text}  |  {genre_text}" if year_text else genre_text
    initials = "".join(w[0].upper() for w in (title or "CM").split()[:2]) or "CM"

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 300 420" width="300" height="420">
  <defs>
    <linearGradient id="bg-{movie_id}" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="{bg_start}"/>
      <stop offset="100%" stop-color="{bg_end}"/>
    </linearGradient>
    <radialGradient id="glow-{movie_id}" cx="50%" cy="26%" r="55%">
      <stop offset="0%" stop-color="{accent}" stop-opacity="0.16"/>
      <stop offset="100%" stop-color="{bg_start}" stop-opacity="0"/>
    </radialGradient>
  </defs>
  <rect width="300" height="420" rx="14" fill="url(#bg-{movie_id})"/>
  <rect width="300" height="420" rx="14" fill="url(#glow-{movie_id})"/>
  <rect x="14" y="14" width="272" height="392" rx="10" fill="none" stroke="rgba(255,255,255,0.14)" stroke-width="1.2"/>
  <circle cx="150" cy="82" r="28" fill="rgba(255,255,255,0.06)" stroke="rgba(255,255,255,0.38)" stroke-width="1.5"/>
  <text x="150" y="90" text-anchor="middle" fill="#FFFFFF" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="19" font-weight="800">{html.escape(initials)}</text>
  {title_svg}
  <line x1="65" y1="265" x2="235" y2="265" stroke="rgba(255,255,255,0.22)" stroke-width="1"/>
  <text x="150" y="294" text-anchor="middle" fill="#D4D4D8" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="13" font-weight="500">{html.escape(meta_line[:32])}</text>
  <rect x="75" y="346" width="150" height="26" rx="13" fill="rgba(255,255,255,0.06)" stroke="rgba(255,255,255,0.2)" stroke-width="1"/>
  <text x="150" y="363" text-anchor="middle" fill="#E4E4E7" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="11" font-weight="600" letter-spacing="1.4">CINEMATCH AI</text>
</svg>"""
    encoded = base64.b64encode(svg.encode("utf-8")).decode("ascii")
    return f"data:image/svg+xml;base64,{encoded}"


def get_poster_source(
    movie: dict[str, Any],
    enable_tmdb_lookup: bool = True,
) -> tuple[str, bool]:
    """Return (image_src_url_or_data_uri, is_live_tmdb_poster)."""
    direct_url = movie.get("poster_url")
    if isinstance(direct_url, str) and direct_url.strip():
        return direct_url.strip(), True

    movie_id = int(movie["movie_id"])
    if enable_tmdb_lookup:
        tmdb_url = fetch_tmdb_poster_url(movie_id)
        if tmdb_url:
            return tmdb_url, True

    placeholder = build_poster_placeholder_svg_data_uri(
        movie_id=movie_id,
        title=str(movie.get("title", "Untitled")),
        genres=movie.get("genres_list", []) or [],
        release_year=movie.get("release_year"),
    )
    return placeholder, False
