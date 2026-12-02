"""CLI script to train and serialize the TF-IDF content-based recommender."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from src.data_loader import load_movies
from src.preprocessing import (
    load_processed_movies,
    preprocess_movies,
    save_processed_movies,
)
from src.recommender import train_recommender


def main() -> int:
    config.ensure_directories()

    processed_df, dataset_meta = load_processed_movies()
    if processed_df is None or processed_df.empty:
        print("No preprocessed dataset found; running preparation pipeline first...")
        raw_df, dataset_meta = load_movies(prefer_full=True, auto_download=False)
        processed_df = preprocess_movies(raw_df)
        save_processed_movies(processed_df, dataset_meta)

    recommender = train_recommender(processed_df, dataset_meta=dataset_meta)
    artifact_path = recommender.save()

    print(
        f"Trained TF-IDF recommender on {recommender.num_movies} movies "
        f"with {recommender.num_features} TF-IDF features."
    )
    print(f"Saved model artifact to: {artifact_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
