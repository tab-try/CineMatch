"""SQLite persistence layer for CineMatch AI user watchlist."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import config


class WatchlistDatabase:
    """Parameterized SQLite storage for saved favorite movies."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        self.db_path = Path(db_path) if db_path is not None else config.DEFAULT_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=10)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_schema(self) -> None:
        """Create watchlist table if it does not exist."""
        with self._connection() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS watchlist (
                    movie_id INTEGER PRIMARY KEY,
                    title TEXT NOT NULL,
                    release_year INTEGER,
                    genres_summary TEXT DEFAULT '',
                    added_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )

    def add_movie(
        self,
        movie_id: int,
        title: str,
        release_year: int | None = None,
        genres_summary: str = "",
    ) -> bool:
        """Save a movie to the watchlist using its unique numeric movie_id."""
        try:
            mid = int(movie_id)
        except (TypeError, ValueError):
            return False

        clean_title = str(title or "").strip()
        if not clean_title:
            return False

        year_val: int | None = None
        if release_year is not None:
            try:
                if release_year == release_year:  # not NaN
                    year_val = int(release_year)
            except (TypeError, ValueError):
                year_val = None

        with self._connection() as conn:
            conn.execute(
                """
                INSERT INTO watchlist (movie_id, title, release_year, genres_summary)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(movie_id) DO UPDATE SET
                    title = excluded.title,
                    release_year = excluded.release_year,
                    genres_summary = excluded.genres_summary
                """,
                (mid, clean_title, year_val, str(genres_summary or "")),
            )
        return True

    def remove_movie(self, movie_id: int) -> bool:
        """Remove a movie from the watchlist by movie_id."""
        try:
            mid = int(movie_id)
        except (TypeError, ValueError):
            return False

        with self._connection() as conn:
            cursor = conn.execute(
                "DELETE FROM watchlist WHERE movie_id = ?",
                (mid,),
            )
            return cursor.rowcount > 0

    def is_in_watchlist(self, movie_id: int) -> bool:
        """Return True if movie_id is saved in the watchlist."""
        try:
            mid = int(movie_id)
        except (TypeError, ValueError):
            return False

        with self._connection() as conn:
            row = conn.execute(
                "SELECT 1 FROM watchlist WHERE movie_id = ? LIMIT 1",
                (mid,),
            ).fetchone()
            return row is not None

    def get_watchlist_ids(self) -> list[int]:
        """Return saved movie IDs ordered from most recently added."""
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT movie_id FROM watchlist ORDER BY added_at DESC, rowid DESC"
            ).fetchall()
        return [int(r["movie_id"]) for r in rows]

    def get_watchlist_items(self) -> list[dict[str, Any]]:
        """Return full watchlist rows ordered from most recently added."""
        with self._connection() as conn:
            rows = conn.execute(
                """
                SELECT movie_id, title, release_year, genres_summary, added_at
                FROM watchlist
                ORDER BY added_at DESC, rowid DESC
                """
            ).fetchall()
        return [dict(r) for r in rows]

    def clear_watchlist(self) -> None:
        """Remove all saved movies from the watchlist."""
        with self._connection() as conn:
            conn.execute("DELETE FROM watchlist")
