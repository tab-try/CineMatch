"""Dataset loading and optional TMDB 5000 acquisition for CineMatch AI."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd
import requests

import config

logger = logging.getLogger(__name__)

REQUIRED_MOVIE_COLUMNS = {"id", "title", "overview", "genres"}
REQUIRED_CREDIT_COLUMNS = {"movie_id", "cast", "crew"}


def _validate_csv_columns(path: Path, required_columns: set[str]) -> bool:
    """Return True if CSV exists, is readable, and contains required columns."""
    if not path.exists() or path.stat().st_size == 0:
        return False
    try:
        header_df = pd.read_csv(path, nrows=5)
    except Exception as exc:
        logger.warning("Failed reading CSV header from %s: %s", path, exc)
        return False
    return required_columns.issubset(set(header_df.columns))


def download_tmdb_dataset(
    raw_dir: Path | None = None,
    force: bool = False,
    timeout: int = 30,
) -> tuple[bool, str]:
    """Download TMDB 5000 CSVs from verified public mirrors into data/raw/.

    Downloads to temporary files first and validates expected columns before
    committing so failed/partial downloads never corrupt local files.
    """
    target_dir = raw_dir or config.RAW_DATA_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    movies_dest = target_dir / config.RAW_MOVIES_FILENAME
    credits_dest = target_dir / config.RAW_CREDITS_FILENAME

    if (
        not force
        and _validate_csv_columns(movies_dest, REQUIRED_MOVIE_COLUMNS)
        and _validate_csv_columns(credits_dest, REQUIRED_CREDIT_COLUMNS)
    ):
        return True, "TMDB 5000 raw CSV files are already present and valid."

    file_specs = [
        ("movies", movies_dest, REQUIRED_MOVIE_COLUMNS),
        ("credits", credits_dest, REQUIRED_CREDIT_COLUMNS),
    ]

    for key, dest_path, required_cols in file_specs:
        if (
            not force
            and _validate_csv_columns(dest_path, required_cols)
        ):
            continue

        downloaded = False
        last_error = "No mirror URLs configured."
        tmp_path = dest_path.with_suffix(".csv.tmp")

        for url in config.TMDB_SOURCE_URLS.get(key, []):
            try:
                response = requests.get(url, timeout=timeout, stream=True)
                response.raise_for_status()
                with open(tmp_path, "wb") as handle:
                    for chunk in response.iter_content(chunk_size=1024 * 128):
                        if chunk:
                            handle.write(chunk)

                if _validate_csv_columns(tmp_path, required_cols):
                    tmp_path.replace(dest_path)
                    downloaded = True
                    break
                else:
                    last_error = f"Downloaded file from {url} failed schema validation."
                    tmp_path.unlink(missing_ok=True)
            except Exception as exc:
                last_error = f"Failed downloading {key} from {url}: {exc}"
                tmp_path.unlink(missing_ok=True)

        if not downloaded:
            return (
                False,
                f"Could not download {dest_path.name}. {last_error} "
                "You can manually place tmdb_5000_movies.csv and tmdb_5000_credits.csv "
                f"in {target_dir} or continue using the bundled demo dataset.",
            )

    return True, "Successfully downloaded and verified TMDB 5000 dataset."


def merge_movies_and_credits(
    movies_df: pd.DataFrame,
    credits_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Merge movies and credits DataFrames safely on movie ID."""
    df = movies_df.copy()

    # Standardize primary ID column to movie_id
    if "movie_id" not in df.columns and "id" in df.columns:
        df = df.rename(columns={"id": "movie_id"})
    elif "movie_id" in df.columns and "id" in df.columns:
        df = df.drop(columns=["id"])

    df["movie_id"] = pd.to_numeric(df.get("movie_id"), errors="coerce")
    df = df.dropna(subset=["movie_id"]).copy()
    df["movie_id"] = df["movie_id"].astype(int)
    df = df.drop_duplicates(subset=["movie_id"], keep="first")

    if credits_df is None or credits_df.empty:
        if "cast" not in df.columns:
            df["cast"] = "[]"
        if "crew" not in df.columns:
            df["crew"] = "[]"
        return df

    cred = credits_df.copy()
    if "movie_id" not in cred.columns and "id" in cred.columns:
        cred = cred.rename(columns={"id": "movie_id"})

    if "movie_id" not in cred.columns:
        # Fallback if credits uses title only
        if "title" in cred.columns and "title" in df.columns:
            cred_cols = [c for c in ["title", "cast", "crew"] if c in cred.columns]
            cred = cred[cred_cols].drop_duplicates(subset=["title"], keep="first")
            return df.merge(cred, on="title", how="left", suffixes=("", "_credits"))
        df["cast"] = "[]"
        df["crew"] = "[]"
        return df

    cred["movie_id"] = pd.to_numeric(cred["movie_id"], errors="coerce")
    cred = cred.dropna(subset=["movie_id"]).copy()
    cred["movie_id"] = cred["movie_id"].astype(int)
    cred = cred.drop_duplicates(subset=["movie_id"], keep="first")

    keep_cred_cols = ["movie_id"]
    for col in ("cast", "crew"):
        if col in cred.columns:
            keep_cred_cols.append(col)

    merged = df.merge(
        cred[keep_cred_cols],
        on="movie_id",
        how="left",
        suffixes=("", "_credits"),
    )

    for col in ("cast", "crew"):
        if col not in merged.columns:
            merged[col] = "[]"
        merged[col] = merged[col].fillna("[]")

    return merged


def _read_csv_pair(movies_path: Path, credits_path: Path | None) -> pd.DataFrame:
    """Read movies CSV and optional credits CSV safely."""
    movies_df = pd.read_csv(movies_path, low_memory=False)
    credits_df = None
    if credits_path is not None and credits_path.exists() and credits_path.stat().st_size > 0:
        credits_df = pd.read_csv(credits_path, low_memory=False)
    return merge_movies_and_credits(movies_df, credits_df)


def load_movies(
    movies_path: Path | None = None,
    credits_path: Path | None = None,
    prefer_full: bool = True,
    auto_download: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load movie dataset (full TMDB 5000 if available, else bundled demo dataset).

    Returns:
        (merged_raw_dataframe, dataset_info_dict)
    """
    if movies_path is not None:
        if not movies_path.exists():
            raise FileNotFoundError(f"Movies CSV not found at {movies_path}")
        df = _read_csv_pair(movies_path, credits_path)
        return df, {
            "dataset_mode": "custom",
            "is_demo": False,
            "source_label": f"Custom CSV ({movies_path.name})",
            "movies_path": str(movies_path),
            "credits_path": str(credits_path) if credits_path else None,
            "raw_row_count": int(len(df)),
        }

    raw_movies = config.RAW_MOVIES_PATH
    raw_credits = config.RAW_CREDITS_PATH

    if prefer_full:
        has_raw = _validate_csv_columns(raw_movies, REQUIRED_MOVIE_COLUMNS)
        if not has_raw and auto_download:
            ok, msg = download_tmdb_dataset()
            logger.info("Auto-download attempt: %s (%s)", ok, msg)
            has_raw = _validate_csv_columns(raw_movies, REQUIRED_MOVIE_COLUMNS)

        if has_raw:
            cred_to_use = (
                raw_credits
                if _validate_csv_columns(raw_credits, REQUIRED_CREDIT_COLUMNS)
                else None
            )
            df = _read_csv_pair(raw_movies, cred_to_use)
            return df, {
                "dataset_mode": "tmdb_5000",
                "is_demo": False,
                "source_label": "TMDB 5000 Movies Dataset (Full Local CSV)",
                "movies_path": str(raw_movies),
                "credits_path": str(cred_to_use) if cred_to_use else None,
                "raw_row_count": int(len(df)),
            }

    demo_movies = config.DEMO_MOVIES_PATH
    demo_credits = config.DEMO_CREDITS_PATH
    if not demo_movies.exists():
        raise FileNotFoundError(
            "Neither full TMDB 5000 data (data/raw/) nor bundled demo data "
            f"({demo_movies}) was found."
        )

    cred_demo = demo_credits if demo_credits.exists() else None
    df = _read_csv_pair(demo_movies, cred_demo)
    return df, {
        "dataset_mode": "demo",
        "is_demo": True,
        "source_label": "Bundled Demo Dataset (Sample Subset — Not Full TMDB Catalog)",
        "movies_path": str(demo_movies),
        "credits_path": str(cred_demo) if cred_demo else None,
        "raw_row_count": int(len(df)),
    }
