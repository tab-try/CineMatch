# CineMatch AI — System Architecture

## 1. High-Level Overview

CineMatch AI follows a modular layered architecture separating configuration, data ingestion, preprocessing, machine learning inference, persistence, external/placeholder media rendering, and Streamlit presentation components.

```mermaid
flowchart TD
    subgraph DataSources["Data Sources"]
        RAW["data/raw/<br/>tmdb_5000_movies.csv & tmdb_5000_credits.csv"]
        DEMO["data/demo/<br/>demo_movies.csv & demo_credits.csv (35 sample movies)"]
    end

    subgraph Pipeline["Offline / First-Run Data & ML Pipeline"]
        DL["src/data_loader.py<br/>load_movies(), download_tmdb_dataset()"]
        PREP["src/preprocessing.py<br/>preprocess_movies(), safe JSON parsing, weighted soup"]
        PROC["data/processed/<br/>movies_processed.parquet + dataset_meta.json"]
        TRAIN["src/recommender.py<br/>train_recommender() -> TfidfVectorizer"]
        ART["models/<br/>tfidf_recommender.joblib (sparse CSR matrix)"]
    end

    subgraph Runtime["Streamlit Runtime Services"]
        SEARCH["src/search.py<br/>search_movies(), filter_movies_by_genre()"]
        REC["MovieRecommender<br/>recommend_similar(), recommend_from_favorites()"]
        DB["src/database.py<br/>WatchlistDatabase (SQLite)"]
        SQLITE["data/watchlist.db<br/>watchlist table (movie_id PK)"]
        POSTER["src/poster_service.py<br/>Optional TMDB lookup + SVG placeholder"]
    end

    subgraph UI["Streamlit Presentation Layer (app.py)"]
        CSS["src/styles.py<br/>Dark streaming theme CSS"]
        COMP["src/components.py<br/>Cards, grids, detail panel, stat cards"]
        PAGES["6 Interactive Views<br/>Home | Search | Details | AI Recs | Watchlist | About"]
    end

    RAW --> DL
    DEMO --> DL
    DL --> PREP
    PREP --> PROC
    PROC --> TRAIN
    TRAIN --> ART

    PROC --> REC
    ART --> REC
    PROC --> SEARCH
    DB <--> SQLITE
    REC --> PAGES
    SEARCH --> PAGES
    DB --> PAGES
    POSTER --> COMP
    CSS --> PAGES
    COMP --> PAGES
```

## 2. Data & Request Flows

### A. Startup & Artifact Caching Flow
1. `app.py` calls `get_recommender_engine(prefer_full=True)` decorated with `@st.cache_resource`.
2. It checks `data/processed/movies_processed.parquet` and `dataset_meta.json`.
3. If missing or mismatched with the requested mode (`tmdb_5000` vs `demo`), `load_movies()` + `preprocess_movies()` automatically prepare and cache the dataset.
4. `MovieRecommender.load()` verifies that the `movie_ids` inside `models/tfidf_recommender.joblib` match the processed DataFrame; otherwise `train_recommender()` fits a fresh `TfidfVectorizer` and saves the updated artifact.

### B. Single-Movie Recommendation Flow
1. User selects a movie or clicks **Similar** on any movie card or detail page.
2. `MovieRecommender.recommend_similar(movie_id, top_n)` looks up the row index `idx` in `movie_id_to_idx`.
3. Only the single sparse row `tfidf_matrix[idx:idx+1]` is compared against `tfidf_matrix` via `cosine_similarity` ($1 \times N$ operation — no $N \times N$ dense matrix allocated).
4. The source movie index is masked out (`-1.0`), remaining movies are sorted descending by cosine similarity score, and shared metadata explanations (director, genres, cast, keywords) are computed from actual overlapping fields.

### C. Watchlist & Personalized Profile Flow
1. Clicking **+ Save** writes `(movie_id, title, release_year, genres_summary)` into `data/watchlist.db` using parameterized SQL (`INSERT ... ON CONFLICT(movie_id) DO UPDATE`).
2. On browser refresh or app restart, `WatchlistDatabase` queries SQLite by `movie_id`, hydrating full movie details from the active catalog.
3. `MovieRecommender.recommend_from_favorites(movie_ids, top_n)` averages the L2-normalized TF-IDF vectors of the saved movies, re-normalizes the centroid vector, computes $1 \times N$ cosine similarity against all movies, and excludes all saved `movie_id`s from the ranked output.

### D. Poster Service Flow
- If `TMDB_API_KEY` is provided (via `.env`, Streamlit `secrets.toml`, or the sidebar input), `poster_service.py` queries TMDB's `/movie/{id}` endpoint and caches the resulting URL in `data/poster_cache.json`.
- If no API key is configured or the network request is unavailable, `build_poster_placeholder_svg_data_uri()` deterministically generates a crisp, high-contrast SVG poster data URI offline.

## 3. Module Responsibilities

| Module | Responsibility |
| :--- | :--- |
| `config.py` | Central paths, dataset mirror URLs, TF-IDF hyperparameters, feature weights, optional API key resolution |
| `src/utils.py` | Safe `json`/`ast.literal_eval` parsing, text/token normalization, date/runtime/rating formatting |
| `src/data_loader.py` | Optional TMDB download with CSV schema validation, merging movies & credits, demo fallback |
| `src/preprocessing.py` | Deduplication, null handling, JSON column extraction, weighted soup generation, Parquet/CSV persistence |
| `src/recommender.py` | `MovieRecommender`, TF-IDF training, on-demand cosine similarity, watchlist profile aggregation, diagnostics |
| `src/search.py` | Case-insensitive partial/token/fuzzy title matching, spelling suggestions, genre/year/rating filtering |
| `src/database.py` | Parameterized SQLite CRUD operations for persistent single-user local watchlist |
| `src/poster_service.py` | Optional TMDB poster lookup with file cache and deterministic offline SVG poster placeholders |
| `src/components.py` | Reusable Streamlit cards, responsive grids, brand bar, stat cards, and movie details view |
| `src/styles.py` | Dark-theme CSS styling for hero panels, badges, cards, and responsive layout |
| `app.py` | Streamlit multi-page entrypoint, session state management, caching, and navigation |
