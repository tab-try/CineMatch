# CineMatch AI — Viva Questions & Concise Answers

### 1. What is CineMatch AI and what problem does it solve?
CineMatch AI is a content-based movie discovery and recommendation web application built with Python, scikit-learn, SQLite, and Streamlit. It helps users discover similar movies and receive personalized recommendations from their watchlist using film metadata without requiring paid APIs or historical user rating matrices.

### 2. What is content-based filtering, and how does it differ from collaborative filtering?
Content-based filtering recommends items based on item attributes (genres, keywords, cast, director, overview) matched against a target movie or a user's saved profile. Collaborative filtering relies on behavioral patterns across many users (e.g., "users who liked A also liked B"). Content-based filtering works immediately for new items and single users without needing multi-user rating logs.

### 3. Why did you choose TF-IDF over simple Bag-of-Words (CountVectorizer)?
Bag-of-Words treats all words equally regardless of how common they are across the dataset. TF-IDF down-weights ubiquitous terms that appear in many movie descriptions and emphasizes distinctive terms (such as specific themes, directors, or subgenres) that truly characterize a movie.

### 4. Write and explain the TF-IDF formula used in your project.
With `sublinear_tf=True`:
$$\text{tfidf}(t, d) = (1 + \log(\text{tf}(t, d))) \cdot \log\left(\frac{1 + N}{1 + \text{df}(t)}\right)$$
Term frequency is logarithmically dampened so repeating a word many times has diminishing returns, while Inverse Document Frequency ($\log((1+N)/(1+\text{df}(t)))$) boosts rarer, more informative terms across the $N$ movies.

### 5. What is cosine similarity and why is it preferred over Euclidean distance for text vectors?
$$\text{cosine\_similarity}(A, B) = \frac{A \cdot B}{\|A\|\|B\|}$$
Cosine similarity measures the cosine of the angle between two vectors rather than their magnitude. Two movies with similar themes should match even if one has a much longer plot overview than the other; Euclidean distance would penalize length differences.

### 6. Is a cosine similarity score of 0.25 a 25% probability that the user will enjoy the movie?
No. Cosine similarity strictly measures geometric alignment between TF-IDF metadata vectors in $[0, 1]$. It is a content similarity score, not a probability of user enjoyment.

### 7. Why do you collapse spaces in names like `"Science Fiction"` or `"James Cameron"`?
If `"James Cameron"` were left as two tokens (`james` and `cameron`), it would partially match `"James Wan"` or `"Cameron Diaz"` on unrelated movies. Collapsing spaces (`jamescameron`, `sciencefiction`) treats multi-word entities as atomic identifiers.

### 8. How did you weight different metadata features in the recommendation model?
In `src/preprocessing.py`, each movie's text "soup" repeats normalized tokens according to `config.FEATURE_WEIGHTS`: genres (`3x`), director (`3x`), top 4 cast (`2x`), top 8 keywords (`2x`), and overview/tagline (`1x`). This ensures structural signals like genre and director outweigh incidental overview words.

### 9. Why did you avoid creating a dense $N \times N$ all-pairs similarity matrix?
A dense $N \times N$ matrix grows quadratically in memory ($O(N^2)$). Instead, CineMatch AI keeps the TF-IDF matrix in a SciPy sparse CSR format (99.63% sparse on 4,803 movies) and computes $1 \times N$ cosine similarity on demand only for the queried movie or user profile.

### 10. How does personalized recommendation from the Watchlist work?
`recommend_from_favorites()` retrieves the L2-normalized TF-IDF vectors of all saved `movie_id`s, computes their mean vector, L2-normalizes the resulting centroid preference vector, computes cosine similarity against the catalog, and excludes all already-saved movies from the ranked results.

### 11. How do you distinguish ML recommendations from genre filtering in the app?
Genre filtering (`filter_movies_by_genre`) is a deterministic metadata filter matching exact genre tags and sorting by popularity/rating. ML recommendations (`recommend_similar` / `recommend_from_favorites`) rank movies by TF-IDF cosine similarity across overview, keywords, cast, director, and genres, and display cosine scores plus shared-attribute explanations.

### 12. How do you parse JSON-like columns (`genres`, `cast`, `crew`, `keywords`) safely?
`src/utils.py` uses `json.loads()` first and falls back to `ast.literal_eval()`, returning safe empty defaults on nulls or malformed strings. `eval()` is never used, preventing arbitrary code execution on untrusted CSV cells.

### 13. How does the application handle missing descriptions, duplicate IDs, or malformed rows?
`preprocess_movies()` coerces `movie_id` to numeric and drops invalid IDs or blank titles, deduplicates by `movie_id`, fills missing overviews/tags cleanly, flags sparse entries with `has_limited_metadata = True`, and falls back to the normalized title if a soup would otherwise be empty.

### 14. How does your search handle partial titles, case differences, and typos?
`search_movies()` normalizes titles (lowercasing, stripping diacritics and punctuation) and ranks matches in tiers: exact match, prefix match, substring match, all-token match, and fuzzy `difflib.SequenceMatcher` fallback, plus `"Did you mean..."` suggestions when no matches pass threshold.

### 15. Why did you use SQLite for the watchlist and store `movie_id` instead of movie titles?
Movie titles are not guaranteed to be unique (e.g., remakes or shared titles) and may vary by punctuation. Storing the numeric `movie_id` as the SQLite `PRIMARY KEY` guarantees unambiguous, relational persistence across browser refreshes and app restarts using parameterized queries that prevent SQL injection.

### 16. What happens if the TMDB 5000 CSV files are not present when someone clones the repo?
`load_movies()` automatically falls back to the bundled 35-movie demo dataset in `data/demo/`, sets `is_demo = True`, and displays a clear Demo Mode indicator in the UI so the app remains 100% runnable out of the box without misleading users.

### 17. How do movie posters work without a TMDB API key?
`src/poster_service.py` checks if the user configured an optional `TMDB_API_KEY`. When absent (or offline), `build_poster_placeholder_svg_data_uri()` generates a deterministic, high-contrast SVG poster data URI containing the movie title, initials, release year, and genres.

### 18. Why can't you report Precision@K, Recall@K, or Accuracy for this dataset?
The TMDB 5000 dataset contains movie metadata only—it has no user rating logs, clicks, or ground-truth relevance judgments. Reporting offline classification or ranking accuracy without ground-truth interaction data would be fabricated. Instead, we report true structural metrics and clearly labeled proxy diagnostics (genre overlap and diversity).

### 19. How does CineMatch AI handle the cold-start problem?
For **item-to-item** discovery, cold-start is solved immediately as long as a movie has metadata. For **new-user personalization**, an empty watchlist shows a friendly onboarding prompt guiding the user to save movies; once at least one movie is saved, the TF-IDF centroid profile activates.

### 20. How do `@st.cache_resource` and `@st.cache_data` optimize Streamlit performance?
`@st.cache_resource` keeps the `MovieRecommender` (TF-IDF vectorizer + sparse matrix) and `WatchlistDatabase` connection handler in memory across reruns, while `@st.cache_data` caches diagnostic computations. Together with Joblib and Parquet artifacts on disk, restarts load in under a second without retraining every time.

### 21. How does `st.session_state` preserve user workflow across pages?
`app.py` stores `active_page`, `previous_page`, `selected_movie_id`, `search_query`, `search_genre`, `search_page`, and filter settings in `st.session_state`. Navigating from Search results into Movie Details and clicking **Back** restores the exact prior search query, genre filter, and page number.

### 22. What automated tests exist and how do they avoid external network dependencies?
The `pytest` suite (`tests/test_preprocessing.py`, `test_recommender.py`, `test_search.py`, `test_database.py`) uses small synthetic DataFrames, temporary SQLite files (`tmp_path`), and offline demo-mode loading (`prefer_full=False`, `enable_tmdb_lookup=False`) so all tests run fast and deterministically offline.

### 23. What are the main limitations of a pure TF-IDF content-based recommender?
1. Synonyms with different surface words (e.g., `"automobile"` vs. `"car"`) do not match in pure lexical TF-IDF unless bigrams/keywords overlap.
2. It cannot infer quality or crowd consensus from TF-IDF alone (though ratings are shown separately).
3. Recommendations can become narrow ("filter bubble") if the watchlist contains very similar genres.

### 24. What happens to SQLite watchlist persistence on Streamlit Community Cloud?
On ephemeral cloud containers (such as Streamlit Community Cloud), local filesystem writes like `data/watchlist.db` are not guaranteed to survive container restarts or redeploys, and multiple users would share a single local container file. Production multi-user cloud persistence requires an external managed database (e.g., PostgreSQL / Supabase) with user authentication.

### 25. How could CineMatch AI be extended in future iterations?
- Replace or augment TF-IDF with dense sentence-transformer embeddings (`all-MiniLM-L6-v2`) to capture semantic plot similarity.
- Add collaborative filtering / matrix factorization (SVD or ALS) once user rating logs are collected.
- Add diversity re-ranking (e.g., Maximal Marginal Relevance) and external PostgreSQL persistence for multi-user deployment.
