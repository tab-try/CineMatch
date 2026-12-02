# CineMatch AI — Machine Learning Methodology

## 1. Problem Formulation

CineMatch AI addresses **content-based movie recommendation** when no user-item interaction matrix (click logs or collaborative ratings) is available. Given rich descriptive metadata for each film $m_i$ in a catalog of $N$ movies, the system learns a vector representation $\mathbf{v}_i \in \mathbb{R}^d$ and ranks candidate films by geometric similarity in that vector space.

## 2. Data Cleaning & Safe Schema Handling

1. **Merging & Deduplication:** `tmdb_5000_movies.csv` and `tmdb_5000_credits.csv` are merged on `movie_id`. Rows with missing/non-numeric IDs or blank titles are dropped, and duplicate `movie_id` entries are deduplicated.
2. **Safe Structured Parsing:** Columns such as `genres`, `keywords`, `cast`, and `crew` are stored as JSON-formatted strings. They are parsed via `json.loads()` with a fallback to `ast.literal_eval()` (`eval()` is never used), returning empty defaults on malformed or null cells.
3. **Entity Extraction & Token Normalization:**
   - **Genres:** All genre names.
   - **Keywords:** Up to 8 top keywords (`TOP_KEYWORDS_COUNT = 8`).
   - **Cast:** Up to 4 billed actors (`TOP_CAST_COUNT = 4`).
   - **Director:** First crew member whose `job` equals `"Director"`.
   - **Space-stripped entity tokens:** Multi-word names are normalized with `normalize_token()` (e.g., `"Science Fiction"` $\rightarrow$ `"sciencefiction"`, `"James Cameron"` $\rightarrow$ `"jamescameron"`). This prevents unrelated actors or directors sharing a first name (such as `"James"`) from creating spurious overlap.

## 3. Weighted Feature Engineering ("Soup")

To reflect domain importance, different metadata signals are weighted via controlled token repetition before TF-IDF vectorization (`config.FEATURE_WEIGHTS`):

| Feature Group | Weight | Rationale |
| :--- | :---: | :--- |
| Genres | `3` | Primary structural alignment (e.g., Sci-Fi vs. Romance) |
| Director | `3` | Strong stylistic and thematic signature |
| Top Cast (up to 4) | `2` | Actor-driven viewing preferences |
| Keywords (up to 8) | `2` | Specific plot motifs (e.g., `timetravel`, `space`) |
| Overview & Tagline | `1` | Rich narrative vocabulary |

Movies with empty overviews and fewer than 2 metadata tags are flagged with `has_limited_metadata = True` so the interface can warn users when similarity scores rely on sparse evidence.

## 4. TF-IDF Vectorization & Sparse Matrices

We transform the corpus of weighted soups using `sklearn.feature_extraction.text.TfidfVectorizer` with:
- `max_features = 10000`
- `ngram_range = (1, 2)` (captures both single terms and 2-word phrases)
- `stop_words = "english"`
- `sublinear_tf = True`

For term $t$ in movie document $d$ across corpus size $N$:

$$\text{tfidf}(t, d) = \left(1 + \log(\text{tf}(t, d))\right) \cdot \log\left(\frac{1 + N}{1 + \text{df}(t)}\right)$$

Each row is L2-normalized (`norm='l2'`). On the full TMDB 5000 dataset (4,803 movies), the resulting `scipy.sparse.csr_matrix` has shape $(4803, 10000)$ with 177,394 non-zero entries (**99.63% sparsity**), occupying minimal memory compared to a dense representation.

## 5. On-Demand Cosine Similarity

Rather than precomputing an $N \times N$ dense similarity matrix ($4803^2 \approx 23.07\text{M}$ floats, growing quadratically with catalog size), CineMatch AI computes similarity **on demand** for the active query vector $\mathbf{q}$ against all catalog vectors:

$$\text{cosine\_similarity}(\mathbf{q}, \mathbf{v}_j) = \frac{\mathbf{q} \cdot \mathbf{v}_j}{\|\mathbf{q}\| \, \|\mathbf{v}_j\|}$$

- Complexity per query is $O(\text{nnz})$ sparse dot products, taking milliseconds.
- The query movie itself is masked out (`score = -1.0`) so a title never recommends itself.
- Similarity scores lie in $[0, 1]$ and represent **feature-vector overlap**, not a predicted probability of enjoyment.

## 6. Personalized Watchlist Profiling

When a user saves $k$ movies $S = \{m_{i_1}, \dots, m_{i_k}\}$ in their SQLite watchlist:
1. Their L2-normalized TF-IDF row vectors are extracted from `tfidf_matrix`.
2. A centroid preference vector is computed:

$$\mathbf{u} = \frac{\frac{1}{k}\sum_{m \in S} \mathbf{v}_m}{\left\|\frac{1}{k}\sum_{m \in S} \mathbf{v}_m\right\|_2}$$

3. Cosine similarity is computed between $\mathbf{u}$ and all catalog movies.
4. All indices in $S$ are excluded so only unseen candidate movies are returned.

## 7. Evaluation & Limitations

- **Why No Offline Accuracy / Precision / Recall?** The TMDB 5000 dataset provides static movie metadata without real user ratings, click-through logs, or watch histories. Reporting precision@K or F1 without ground-truth user feedback would be invalid.
- **Qualitative & Proxy Diagnostics:** Instead, the app exposes verifiable structural metrics (catalog size, vocabulary dimensions, sparsity) and proxy diagnostics (mean genre-overlap rate and genre diversity across sample top-5 queries), clearly labeled as proxy indicators.
- **Cold-Start Behavior:** Single-movie recommendations work immediately with zero user history; personalized watchlist recommendations gracefully guide new users when their watchlist is empty.
- **Future Enhancements:** Adding collaborative filtering / implicit feedback when user interaction logs are collected, or hybridizing TF-IDF with dense sentence-transformer embeddings for deeper plot semantics.
