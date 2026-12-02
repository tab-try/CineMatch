# CineMatch AI — Intelligent Movie Recommendation System

**Tagline:** *Discover Your Next Favorite Movie*

CineMatch AI is an end-to-end, content-based movie discovery and recommendation web application built with **Python**, **scikit-learn**, **SciPy sparse matrices**, **SQLite**, and **Streamlit**. It operates completely offline with zero paid APIs or external cloud databases required, while supporting optional live poster retrieval via a user-provided TMDB API key.

---

## Problem Statement & Objectives

Modern streaming catalogs host thousands of titles, making manual discovery slow and rigid genre filters insufficient for capturing deeper thematic, directorial, and cast similarities.

**Objectives:**
1. Clean and merge raw movie and credits metadata safely into a weighted text representation.
2. Build an interpretable, memory-efficient TF-IDF + on-demand cosine similarity recommender without allocating dense $N \times N$ matrices.
3. Provide a polished dark-themed discovery interface with search, filtering, detailed movie views, watchlist persistence, and multi-movie personalized recommendations.
4. Ensure reliable first-run execution in both **Full TMDB 5000 Mode** and **Bundled Demo Mode**, backed by automated `pytest` tests and transparent diagnostics.

---

## Implemented Features

- **Home / Discover:** Hero featured popular movie, real dataset statistics, genre quick-browse shortcuts, popular-in-catalog showcase, and personalized watchlist picks when saved movies exist.
- **Smart Search & Metadata Filtering:** Case-insensitive partial, token-based, and fuzzy title search with `"Did you mean..."` spelling suggestions, plus genre, release-year range, TMDB rating, and sort controls with pagination.
- **Movie Details:** Poster (live TMDB or deterministic offline SVG placeholder), overview, genres, release date/year, TMDB rating with vote count and scale, runtime, original language, director, top cast, keywords, watchlist toggle, and **Find Similar Movies** CTA.
- **AI Recommendations:** Top 5–10 content-based recommendations with **Cosine Similarity** scores (explicitly labeled as content similarity, not probability) and factual explanations of shared director, genres, cast, and themes.
- **My Watchlist (SQLite Persistence):** Saves favorites by unique numeric `movie_id` in `data/watchlist.db` across browser refreshes and app restarts, and builds an aggregated TF-IDF user profile vector for personalized recommendations excluding already-saved titles.
- **About & Model Evaluation:** Explains architecture, TF-IDF math, cosine similarity, live catalog statistics, proxy diagnostics (clearly labeled as non-ground-truth), cold-start behavior, and limitations.

---

## Tech Stack

- **Language:** Python 3.11+ (tested on Python 3.14.5)
- **Web Framework & Styling:** Streamlit + custom responsive dark CSS
- **Machine Learning:** scikit-learn (`TfidfVectorizer`, `cosine_similarity`), SciPy CSR sparse matrices, NumPy
- **Data Processing:** Pandas, PyArrow (Parquet caching), Joblib
- **Persistence:** SQLite3 (parameterized SQL)
- **Optional Media Lookup:** Requests (TMDB v3 API when user provides `TMDB_API_KEY`)
- **Testing:** pytest

---

## Architecture & ML Workflow

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the Mermaid architecture diagram and [docs/ML_METHODOLOGY.md](docs/ML_METHODOLOGY.md) for full mathematical details.

### Weighted Feature Engineering + TF-IDF
1. Movies and credits are merged on `movie_id` and deduplicated.
2. JSON metadata columns (`genres`, `keywords`, `cast`, `crew`) are parsed safely with `json.loads` / `ast.literal_eval` (never `eval()`).
3. Multi-word entity names are normalized into single tokens (e.g., `Science Fiction` $\rightarrow$ `sciencefiction`, `James Cameron` $\rightarrow$ `jamescameron`).
4. Weighted soup construction: `genres (3x) + director (3x) + top 4 cast (2x) + top 8 keywords (2x) + overview/tagline (1x)`.
5. `TfidfVectorizer` (`max_features=10000`, `ngram_range=(1, 2)`, `sublinear_tf=True`, `stop_words="english"`) encodes the catalog into a sparse CSR matrix.

### Cosine Similarity Formula
On-demand $1 \times N$ sparse cosine similarity is computed between the query vector $\mathbf{q}$ (or normalized watchlist centroid vector) and catalog vectors $\mathbf{v}_j$:

$$\text{similarity}(\mathbf{q}, \mathbf{v}_j) = \frac{\mathbf{q} \cdot \mathbf{v}_j}{\|\mathbf{q}\| \, \|\mathbf{v}_j\|}$$

---

## Dataset Setup

### Option A: Full TMDB 5000 Movies Dataset (4,803 movies)
1. Download `tmdb_5000_movies.csv` and `tmdb_5000_credits.csv` from Kaggle or run:
   ```powershell
   python scripts/prepare_data.py --download
   ```
   *(Or place both CSV files manually inside `data/raw/`.)*
2. Preprocess and train artifacts:
   ```powershell
   python scripts/prepare_data.py
   python scripts/train_model.py
   ```

### Option B: Zero-Setup Bundled Demo Mode (35 real sample movies)
If `data/raw/` is empty, CineMatch AI automatically launches using `data/demo/demo_movies.csv` and `data/demo/demo_credits.csv` and clearly displays a **Demo Mode (Sample Subset)** badge in the UI.

---

## Installation & Running Locally

### Windows (PowerShell)
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts/prepare_data.py
python scripts/train_model.py
streamlit run app.py
```

### Linux / macOS
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/prepare_data.py
python scripts/train_model.py
streamlit run app.py
```

> **Note:** On startup, `app.py` also automatically prepares the processed dataset and trains the TF-IDF model if `data/processed/` or `models/` artifacts are missing, so manual script runs are optional after initial setup.

### Optional TMDB Poster Lookup
Copy `.env.example` to `.env` and add your free TMDB API key (`TMDB_API_KEY=...`), or paste it into the sidebar input at runtime. Without an API key, deterministic SVG poster placeholders are rendered cleanly offline.

---

## Deployment (Streamlit Community Cloud)

1. Push the repository to GitHub (note: `data/demo/` is included so the app boots immediately even without `data/raw/`).
2. In Streamlit Community Cloud, set the entrypoint to `app.py`.
3. Add optional `TMDB_API_KEY = "..."` in **App Settings → Secrets** if live posters are desired.
4. **Persistence Caveat:** Local SQLite (`data/watchlist.db`) works reliably on local machines across browser refreshes and restarts, but ephemeral cloud containers may reset local files across redeploys and share container disk across visitors. Multi-user cloud persistence would require an external database (e.g., PostgreSQL).

---

## Project Structure

```text
cine recomend/
├── app.py
├── config.py
├── requirements.txt
├── .env.example
├── .gitignore
├── .streamlit/
│   └── config.toml
├── data/
│   ├── raw/          # Place tmdb_5000_movies.csv & tmdb_5000_credits.csv here
│   ├── processed/    # Auto-generated Parquet & metadata JSON
│   └── demo/         # Bundled 35-movie real sample CSVs
├── models/           # Cached tfidf_recommender.joblib artifact
├── scripts/
│   ├── prepare_data.py
│   └── train_model.py
├── src/
│   ├── __init__.py
│   ├── components.py
│   ├── data_loader.py
│   ├── database.py
│   ├── poster_service.py
│   ├── preprocessing.py
│   ├── recommender.py
│   ├── search.py
│   ├── styles.py
│   └── utils.py
├── tests/
│   ├── test_database.py
│   ├── test_preprocessing.py
│   ├── test_recommender.py
│   └── test_search.py
└── docs/
    ├── ARCHITECTURE.md
    ├── ML_METHODOLOGY.md
    ├── PRESENTATION_GUIDE.md
    └── VIVA_QUESTIONS.md
```

---

## Running Automated Tests

```powershell
pytest -v
```

All tests use isolated synthetic fixtures or offline demo data and require no internet access.

---

## Demonstration Walkthrough

1. Launch `streamlit run app.py`.
2. On **Home / Discover**, search for `"Avatar"` (or click a genre pill such as `Science Fiction`).
3. Open **Details** for *Avatar* to inspect cast, director, runtime, overview, and TMDB rating.
4. Click **✨ Find Similar Movies** to view TF-IDF cosine similarity recommendations and shared-metadata explanations.
5. Click **+ Add to Watchlist** on several movies, refresh the browser, and open **My Watchlist** to verify SQLite persistence and personalized recommendations excluding saved titles.
6. Open **About / How It Works → Model Evaluation & Diagnostics** to show real catalog dimensions, sparsity, and sample queries.

---

## Known Limitations & Future Scope

- **No Collaborative Signals:** Pure content-based filtering does not capture crowd taste beyond static metadata and TMDB vote averages.
- **Lexical Matching:** TF-IDF matches exact unigrams/bigrams rather than deep synonyms; dense sentence-transformer embeddings could improve semantic recall in future work.
- **Single-User Local SQLite:** Designed for local single-user demonstrations; external DB + auth would be needed for multi-user production hosting.
