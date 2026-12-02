"""Central configuration for CineMatch AI."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# Project root resolved relative to this file
PROJECT_ROOT: Path = Path(__file__).resolve().parent

# Load .env if present (never commit .env to version control)
load_dotenv(PROJECT_ROOT / ".env")

# Application identity
APP_NAME: str = "CineMatch AI"
APP_TAGLINE: str = "Discover Your Next Favorite Movie"
APP_VERSION: str = "1.0.0"

# Directory paths
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
DEMO_DATA_DIR: Path = DATA_DIR / "demo"
MODELS_DIR: Path = PROJECT_ROOT / "models"

# Raw dataset files (TMDB 5000 format)
RAW_MOVIES_FILENAME: str = "tmdb_5000_movies.csv"
RAW_CREDITS_FILENAME: str = "tmdb_5000_credits.csv"
RAW_MOVIES_PATH: Path = RAW_DATA_DIR / RAW_MOVIES_FILENAME
RAW_CREDITS_PATH: Path = RAW_DATA_DIR / RAW_CREDITS_FILENAME

# Bundled demo dataset files
DEMO_MOVIES_PATH: Path = DEMO_DATA_DIR / "demo_movies.csv"
DEMO_CREDITS_PATH: Path = DEMO_DATA_DIR / "demo_credits.csv"

# Processed dataset & model artifacts
PROCESSED_MOVIES_PATH: Path = PROCESSED_DATA_DIR / "movies_processed.parquet"
PROCESSED_MOVIES_CSV_PATH: Path = PROCESSED_DATA_DIR / "movies_processed.csv"
DATASET_META_PATH: Path = PROCESSED_DATA_DIR / "dataset_meta.json"
MODEL_ARTIFACT_PATH: Path = MODELS_DIR / "tfidf_recommender.joblib"

# Local SQLite persistence
DEFAULT_DB_PATH: Path = Path(
    os.getenv("CINEMATCH_DB_PATH", str(DATA_DIR / "watchlist.db"))
)

# Verified public mirror URLs (Kaggle / GitHub public educational mirrors of TMDB 5000).
# Users may also manually download from Kaggle and place CSVs in data/raw/.
TMDB_SOURCE_URLS: dict[str, list[str]] = {
    "movies": [
        "https://raw.githubusercontent.com/harshitcodes/tmdb_movie_data_analysis/master/tmdb-5000-movie-dataset/tmdb_5000_movies.csv",
        "https://raw.githubusercontent.com/rashida048/Datasets/master/tmdb_5000_movies.csv",
    ],
    "credits": [
        "https://raw.githubusercontent.com/harshitcodes/tmdb_movie_data_analysis/master/tmdb-5000-movie-dataset/tmdb_5000_credits.csv",
        "https://raw.githubusercontent.com/rashida048/Datasets/master/tmdb_5000_credits.csv",
    ],
}

# Machine learning hyperparameters
TFIDF_MAX_FEATURES: int = 10000
TFIDF_NGRAM_RANGE: tuple[int, int] = (1, 2)
TFIDF_STOP_WORDS: str = "english"
TFIDF_MIN_DF: int = 1
DEFAULT_TOP_N: int = 8
MIN_TOP_N: int = 5
MAX_TOP_N: int = 10

# Feature weights (implemented via controlled token repetition in soup)
FEATURE_WEIGHTS: dict[str, int] = {
    "genres": 3,
    "keywords": 2,
    "director": 3,
    "cast": 2,
    "overview": 1,
}
TOP_CAST_COUNT: int = 4
TOP_KEYWORDS_COUNT: int = 8

# TMDB Poster API configuration (optional, user-supplied key only)
TMDB_IMAGE_BASE_URL: str = "https://image.tmdb.org/t/p/w500"
TMDB_API_BASE_URL: str = "https://api.themoviedb.org/3"
POSTER_CACHE_DIR: Path = DATA_DIR / "poster_cache.json"
REQUEST_TIMEOUT_SECONDS: int = 5


def get_tmdb_api_key() -> str | None:
    """Return TMDB API key from environment or Streamlit secrets if configured."""
    env_key = os.getenv("TMDB_API_KEY", "").strip()
    if env_key:
        return env_key
    try:
        import streamlit as st

        secret_key = st.secrets.get("TMDB_API_KEY", "")
        if isinstance(secret_key, str) and secret_key.strip():
            return secret_key.strip()
    except Exception:
        pass
    return None


def ensure_directories() -> None:
    """Ensure required data and model directories exist."""
    for directory in (
        DATA_DIR,
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        DEMO_DATA_DIR,
        MODELS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
