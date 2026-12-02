"""Tests for SQLite watchlist persistence."""

from __future__ import annotations

from pathlib import Path

from src.database import WatchlistDatabase


def test_watchlist_crud_and_persistence_across_restart(tmp_path: Path) -> None:
    db_file = tmp_path / "test_watchlist.db"
    db1 = WatchlistDatabase(db_file)

    assert db1.get_watchlist_ids() == []
    assert db1.add_movie(19995, "Avatar", 2009, "Action, Science Fiction") is True
    assert db1.add_movie(27205, "Inception", 2010, "Action, Science Fiction") is True

    # Re-adding same ID updates cleanly without duplicating
    assert db1.add_movie(19995, "Avatar", 2009, "Action, Adventure") is True
    assert set(db1.get_watchlist_ids()) == {19995, 27205}
    assert db1.is_in_watchlist(19995) is True

    # Simulate app/browser restart by creating a new WatchlistDatabase instance on the same file
    db2 = WatchlistDatabase(db_file)
    assert set(db2.get_watchlist_ids()) == {19995, 27205}
    items = db2.get_watchlist_items()
    assert len(items) == 2

    # Remove one item
    assert db2.remove_movie(19995) is True
    assert db2.is_in_watchlist(19995) is False
    assert db2.get_watchlist_ids() == [27205]

    # Removing non-existent item returns False cleanly
    assert db2.remove_movie(999999) is False

    # Clear watchlist
    db2.clear_watchlist()
    assert db2.get_watchlist_ids() == []


def test_watchlist_rejects_invalid_inputs(tmp_path: Path) -> None:
    db = WatchlistDatabase(tmp_path / "invalid_test.db")
    assert db.add_movie("not_an_int", "Title") is False  # type: ignore[arg-type]
    assert db.add_movie(123, "   ") is False
    assert db.is_in_watchlist("bad") is False  # type: ignore[arg-type]
