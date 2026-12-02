"""CLI script to acquire (optional), load, clean, and save the movie dataset."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from src.data_loader import download_tmdb_dataset, load_movies
from src.preprocessing import preprocess_movies, save_processed_movies


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Prepare CineMatch AI movie dataset (TMDB 5000 or bundled demo)."
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Attempt to download TMDB 5000 CSVs into data/raw/ if missing.",
    )
    parser.add_argument(
        "--demo-only",
        action="store_true",
        help="Force preparation from the bundled demo dataset.",
    )
    args = parser.parse_args()

    config.ensure_directories()

    if args.download and not args.demo_only:
        print("Attempting to download TMDB 5000 dataset into data/raw/...")
        ok, msg = download_tmdb_dataset()
        print(msg)

    raw_df, dataset_meta = load_movies(
        prefer_full=not args.demo_only,
        auto_download=False,
    )
    print(f"Loaded {len(raw_df)} rows from: {dataset_meta['source_label']}")

    processed_df = preprocess_movies(raw_df)
    saved_path = save_processed_movies(processed_df, dataset_meta)
    print(
        f"Saved {len(processed_df)} preprocessed movies to {saved_path} "
        f"(mode={dataset_meta['dataset_mode']})."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
