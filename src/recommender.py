"""Content-based TF-IDF and on-demand cosine similarity recommendation engine."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import config


class MovieRecommender:
    """Sparse TF-IDF content-based movie recommender."""

    def __init__(
        self,
        movies_df: pd.DataFrame,
        vectorizer: TfidfVectorizer,
        tfidf_matrix: csr_matrix,
        dataset_meta: dict[str, Any] | None = None,
    ) -> None:
        self.movies_df = movies_df.reset_index(drop=True)
        self.vectorizer = vectorizer
        self.tfidf_matrix = tfidf_matrix
        self.dataset_meta = dataset_meta or {}
        self.movie_ids: list[int] = self.movies_df["movie_id"].astype(int).tolist()
        self.movie_id_to_idx: dict[int, int] = {
            mid: idx for idx, mid in enumerate(self.movie_ids)
        }

    @property
    def num_movies(self) -> int:
        return int(len(self.movies_df))

    @property
    def num_features(self) -> int:
        return int(self.tfidf_matrix.shape[1]) if self.tfidf_matrix.ndim == 2 else 0

    def get_movie_details(self, movie_id: int) -> dict[str, Any] | None:
        """Return metadata dictionary for a single movie ID, or None if missing."""
        try:
            mid = int(movie_id)
        except (TypeError, ValueError):
            return None
        idx = self.movie_id_to_idx.get(mid)
        if idx is None:
            return None
        row = self.movies_df.iloc[idx]
        return row.to_dict()

    def _explain_similarity(
        self,
        source_genres: set[str],
        source_keywords: set[str],
        source_cast: set[str],
        source_director: str,
        candidate_row: pd.Series,
    ) -> dict[str, Any]:
        """Build factual explanation of shared metadata between source and candidate."""
        cand_genres = set(candidate_row.get("genres_list", []) or [])
        cand_keywords = set(candidate_row.get("keywords_list", []) or [])
        cand_cast = set(candidate_row.get("cast_list", []) or [])
        cand_director = str(candidate_row.get("director", "") or "")

        shared_genres = sorted(source_genres & cand_genres)
        shared_keywords = sorted(source_keywords & cand_keywords)
        shared_cast = sorted(source_cast & cand_cast)
        same_director = bool(
            source_director and cand_director and source_director.lower() == cand_director.lower()
        )

        reasons: list[str] = []
        if same_director:
            reasons.append(f"Same director ({cand_director})")
        if shared_genres:
            reasons.append(f"Shared genres: {', '.join(shared_genres[:3])}")
        if shared_cast:
            reasons.append(f"Shared cast: {', '.join(shared_cast[:2])}")
        if shared_keywords:
            reasons.append(f"Shared themes: {', '.join(shared_keywords[:3])}")
        if not reasons:
            reasons.append("Similar overview vocabulary and thematic terms in TF-IDF space")

        return {
            "shared_genres": shared_genres,
            "shared_keywords": shared_keywords,
            "shared_cast": shared_cast,
            "same_director": same_director,
            "reason_summary": " • ".join(reasons),
        }

    def recommend_similar(
        self,
        movie_id: int,
        top_n: int = config.DEFAULT_TOP_N,
    ) -> dict[str, Any]:
        """Compute on-demand cosine similarity and return top_n similar movies."""
        try:
            mid = int(movie_id)
        except (TypeError, ValueError):
            return {
                "found": False,
                "source_movie": None,
                "recommendations": [],
                "message": "Invalid movie ID provided.",
            }

        idx = self.movie_id_to_idx.get(mid)
        if idx is None:
            return {
                "found": False,
                "source_movie": None,
                "recommendations": [],
                "message": f"Movie ID {mid} was not found in the active catalog.",
            }

        top_n = max(1, min(int(top_n), max(1, self.num_movies - 1)))
        source_row = self.movies_df.iloc[idx]

        # On-demand 1-vs-N sparse cosine similarity (no dense N x N matrix allocated)
        query_vector = self.tfidf_matrix[idx : idx + 1]
        scores = cosine_similarity(query_vector, self.tfidf_matrix).ravel()
        scores[idx] = -1.0  # Exclude source movie from its own recommendations

        ranked_indices = np.argsort(scores)[::-1]
        source_genres = set(source_row.get("genres_list", []) or [])
        source_keywords = set(source_row.get("keywords_list", []) or [])
        source_cast = set(source_row.get("cast_list", []) or [])
        source_director = str(source_row.get("director", "") or "")

        recommendations: list[dict[str, Any]] = []
        for cand_idx in ranked_indices:
            if int(cand_idx) == idx:
                continue
            cand_row = self.movies_df.iloc[int(cand_idx)]
            score = float(max(0.0, scores[int(cand_idx)]))
            explanation = self._explain_similarity(
                source_genres=source_genres,
                source_keywords=source_keywords,
                source_cast=source_cast,
                source_director=source_director,
                candidate_row=cand_row,
            )
            item = cand_row.to_dict()
            item["similarity_score"] = score
            item["explanation"] = explanation
            recommendations.append(item)
            if len(recommendations) >= top_n:
                break

        note = None
        if bool(source_row.get("has_limited_metadata", False)):
            note = (
                "This title has limited overview/metadata in the dataset, so cosine "
                "similarity scores rely on fewer features."
            )

        return {
            "found": True,
            "source_movie": source_row.to_dict(),
            "recommendations": recommendations,
            "message": note or "Recommendations ranked by TF-IDF cosine similarity.",
            "has_limited_metadata": bool(source_row.get("has_limited_metadata", False)),
        }

    def recommend_similar_for_movie(
        self,
        movie: dict[str, Any],
        top_n: int = config.DEFAULT_TOP_N,
    ) -> dict[str, Any]:
        """Recommend similar local catalog movies for an in-catalog OR external API movie."""
        if not movie or "movie_id" not in movie:
            return {
                "found": False,
                "source_movie": None,
                "recommendations": [],
                "message": "Invalid movie metadata provided.",
            }

        mid = int(movie["movie_id"])
        if mid in self.movie_id_to_idx:
            return self.recommend_similar(mid, top_n=top_n)

        soup = str(movie.get("soup") or movie.get("overview") or movie.get("title") or "").strip()
        if not soup:
            return {
                "found": False,
                "source_movie": movie,
                "recommendations": [],
                "message": "Not enough metadata to compute TF-IDF similarity for this title.",
            }

        top_n = max(1, min(int(top_n), self.num_movies))
        query_vector = self.vectorizer.transform([soup])
        scores = cosine_similarity(query_vector, self.tfidf_matrix).ravel()
        ranked_indices = np.argsort(scores)[::-1]

        source_genres = set(movie.get("genres_list", []) or [])
        source_keywords = set(movie.get("keywords_list", []) or [])
        source_cast = set(movie.get("cast_list", []) or [])
        source_director = str(movie.get("director", "") or "")

        recommendations: list[dict[str, Any]] = []
        for cand_idx in ranked_indices:
            cand_row = self.movies_df.iloc[int(cand_idx)]
            if int(cand_row["movie_id"]) == mid:
                continue
            score = float(max(0.0, scores[int(cand_idx)]))
            explanation = self._explain_similarity(
                source_genres=source_genres,
                source_keywords=source_keywords,
                source_cast=source_cast,
                source_director=source_director,
                candidate_row=cand_row,
            )
            item = cand_row.to_dict()
            item["similarity_score"] = score
            item["explanation"] = explanation
            recommendations.append(item)
            if len(recommendations) >= top_n:
                break

        return {
            "found": True,
            "source_movie": movie,
            "recommendations": recommendations,
            "message": "Local catalog recommendations ranked against live TMDB metadata.",
            "has_limited_metadata": bool(movie.get("has_limited_metadata", False)),
        }

    def recommend_from_favorites(
        self,
        movie_ids: list[int],
        top_n: int = config.DEFAULT_TOP_N,
        external_movies: dict[int, dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Build a user profile vector from saved favorites and rank unseen movies."""
        if not movie_ids:
            return {
                "valid_seed_count": 0,
                "seed_movies": [],
                "recommendations": [],
                "message": "Your watchlist is empty. Save movies to unlock personalized AI recommendations.",
            }

        valid_indices: list[int] = []
        external_seeds: list[dict[str, Any]] = []
        seen_ids: set[int] = set()
        ext_map = external_movies or {}

        for raw_id in movie_ids:
            try:
                mid = int(raw_id)
            except (TypeError, ValueError):
                continue
            if mid in seen_ids:
                continue
            idx = self.movie_id_to_idx.get(mid)
            if idx is not None:
                seen_ids.add(mid)
                valid_indices.append(idx)
            elif mid in ext_map:
                seen_ids.add(mid)
                external_seeds.append(ext_map[mid])

        if not valid_indices and not external_seeds:
            return {
                "valid_seed_count": 0,
                "seed_movies": [],
                "recommendations": [],
                "message": "None of the provided movie IDs matched the active catalog.",
            }

        available_candidates = self.num_movies - len(valid_indices)
        if available_candidates <= 0:
            return {
                "valid_seed_count": len(valid_indices) + len(external_seeds),
                "seed_movies": [self.movies_df.iloc[i].to_dict() for i in valid_indices] + external_seeds,
                "recommendations": [],
                "message": "All movies in the current catalog are already in your watchlist.",
            }

        top_n = max(1, min(int(top_n), available_candidates))

        # Aggregate L2-normalized TF-IDF rows from local and external seed movies
        vector_parts: list[np.ndarray] = []
        if valid_indices:
            vector_parts.append(np.asarray(self.tfidf_matrix[valid_indices].toarray()))
        if external_seeds:
            ext_soups = [
                str(m.get("soup") or m.get("overview") or m.get("title") or "")
                for m in external_seeds
            ]
            ext_vecs = self.vectorizer.transform(ext_soups).toarray()
            vector_parts.append(np.asarray(ext_vecs))

        combined_vecs = np.vstack(vector_parts)
        profile_mean = combined_vecs.mean(axis=0, keepdims=True)
        norm = np.linalg.norm(profile_mean)
        if norm > 0:
            profile_mean = profile_mean / norm

        scores = cosine_similarity(profile_mean, self.tfidf_matrix).ravel()
        for seed_idx in valid_indices:
            scores[seed_idx] = -1.0  # Exclude already-saved titles

        seed_rows = [self.movies_df.iloc[i].to_dict() for i in valid_indices] + external_seeds
        agg_genres: set[str] = set()
        agg_keywords: set[str] = set()
        agg_cast: set[str] = set()
        seed_directors: set[str] = set()
        for row in seed_rows:
            agg_genres.update(row.get("genres_list", []) or [])
            agg_keywords.update(row.get("keywords_list", []) or [])
            agg_cast.update(row.get("cast_list", []) or [])
            d = str(row.get("director", "") or "").strip()
            if d:
                seed_directors.add(d)

        ranked_indices = np.argsort(scores)[::-1]
        excluded_set = set(valid_indices)
        recommendations: list[dict[str, Any]] = []

        for cand_idx in ranked_indices:
            c_idx = int(cand_idx)
            if c_idx in excluded_set:
                continue
            cand_row = self.movies_df.iloc[c_idx]
            cand_director = str(cand_row.get("director", "") or "").strip()
            shared_genres = sorted(agg_genres & set(cand_row.get("genres_list", []) or []))
            shared_keywords = sorted(agg_keywords & set(cand_row.get("keywords_list", []) or []))
            shared_cast = sorted(agg_cast & set(cand_row.get("cast_list", []) or []))
            same_director = cand_director in seed_directors

            reasons: list[str] = []
            if same_director:
                reasons.append(f"Director from your watchlist ({cand_director})")
            if shared_genres:
                reasons.append(f"Matches watchlist genres: {', '.join(shared_genres[:3])}")
            if shared_cast:
                reasons.append(f"Features familiar cast: {', '.join(shared_cast[:2])}")
            if shared_keywords:
                reasons.append(f"Shared themes: {', '.join(shared_keywords[:3])}")
            if not reasons:
                reasons.append("Matches overall text profile of your saved movies")

            item = cand_row.to_dict()
            item["similarity_score"] = float(max(0.0, scores[c_idx]))
            item["explanation"] = {
                "shared_genres": shared_genres,
                "shared_keywords": shared_keywords,
                "shared_cast": shared_cast,
                "same_director": same_director,
                "reason_summary": " • ".join(reasons),
            }
            recommendations.append(item)
            if len(recommendations) >= top_n:
                break

        total_seeds = len(seed_rows)
        return {
            "valid_seed_count": total_seeds,
            "seed_movies": seed_rows,
            "recommendations": recommendations,
            "message": (
                f"Personalized profile built by averaging TF-IDF vectors across "
                f"{total_seeds} saved movie(s)."
            ),
        }

    def compute_evaluation_diagnostics(self, sample_top_n: int = 5) -> dict[str, Any]:
        """Compute genuine catalog statistics and qualitative/proxy diagnostics."""
        all_genres: set[str] = set()
        for g_list in self.movies_df["genres_list"]:
            if isinstance(g_list, list):
                all_genres.update(g_list)

        n_rows, n_cols = self.tfidf_matrix.shape
        total_cells = max(1, n_rows * n_cols)
        nnz = int(self.tfidf_matrix.nnz)
        sparsity_pct = (1.0 - (nnz / total_cells)) * 100.0

        limited_count = int(self.movies_df["has_limited_metadata"].sum())

        # Select up to 5 deterministic sample movies (prioritizing well-known or high-popularity titles)
        if "popularity" in self.movies_df.columns and self.movies_df["popularity"].notna().any():
            sample_df = self.movies_df.sort_values("popularity", ascending=False).head(5)
        else:
            sample_df = self.movies_df.head(5)

        sample_queries: list[dict[str, Any]] = []
        overlap_rates: list[float] = []
        diversity_counts: list[int] = []

        for _, row in sample_df.iterrows():
            mid = int(row["movie_id"])
            res = self.recommend_similar(mid, top_n=sample_top_n)
            recs = res.get("recommendations", [])
            src_genres = set(row.get("genres_list", []) or [])

            genre_matches = 0
            rec_unique_genres: set[str] = set()
            rec_summaries = []
            for rec in recs:
                r_genres = set(rec.get("genres_list", []) or [])
                rec_unique_genres.update(r_genres)
                if src_genres and (src_genres & r_genres):
                    genre_matches += 1
                rec_summaries.append(
                    {
                        "title": rec["title"],
                        "similarity_score": round(float(rec["similarity_score"]), 4),
                        "genres": ", ".join(rec.get("genres_list", [])[:3]),
                    }
                )

            if recs and src_genres:
                overlap_rates.append(genre_matches / len(recs))
            if recs:
                diversity_counts.append(len(rec_unique_genres))

            sample_queries.append(
                {
                    "movie_id": mid,
                    "title": row["title"],
                    "genres": ", ".join(row.get("genres_list", [])[:3]),
                    "top_recommendations": rec_summaries,
                }
            )

        return {
            "num_movies": self.num_movies,
            "num_genres": len(all_genres),
            "tfidf_dimensions": (int(n_rows), int(n_cols)),
            "tfidf_nnz": nnz,
            "matrix_sparsity_pct": round(sparsity_pct, 2),
            "limited_metadata_count": limited_count,
            "proxy_mean_genre_overlap": (
                round(float(np.mean(overlap_rates)) * 100.0, 1) if overlap_rates else None
            ),
            "proxy_mean_genre_diversity": (
                round(float(np.mean(diversity_counts)), 2) if diversity_counts else None
            ),
            "sample_queries": sample_queries,
        }

    def save(self, artifact_path: Path | None = None) -> Path:
        """Persist trained vectorizer, sparse matrix, and metadata via joblib."""
        config.ensure_directories()
        target = artifact_path or config.MODEL_ARTIFACT_PATH
        payload = {
            "vectorizer": self.vectorizer,
            "tfidf_matrix": self.tfidf_matrix,
            "movie_ids": self.movie_ids,
            "dataset_meta": self.dataset_meta,
        }
        joblib.dump(payload, target, compress=3)
        return target

    @classmethod
    def load(
        cls,
        movies_df: pd.DataFrame,
        artifact_path: Path | None = None,
        dataset_meta: dict[str, Any] | None = None,
    ) -> "MovieRecommender | None":
        """Load cached joblib model artifact if it matches the active processed dataset."""
        target = artifact_path or config.MODEL_ARTIFACT_PATH
        if not target.exists():
            return None
        try:
            payload = joblib.load(target)
            saved_ids = payload.get("movie_ids")
            current_ids = movies_df["movie_id"].astype(int).tolist()
            if saved_ids != current_ids:
                return None
            return cls(
                movies_df=movies_df,
                vectorizer=payload["vectorizer"],
                tfidf_matrix=payload["tfidf_matrix"],
                dataset_meta=dataset_meta or payload.get("dataset_meta", {}),
            )
        except Exception:
            return None


def train_recommender(
    movies_df: pd.DataFrame,
    dataset_meta: dict[str, Any] | None = None,
    max_features: int = config.TFIDF_MAX_FEATURES,
    ngram_range: tuple[int, int] = config.TFIDF_NGRAM_RANGE,
    min_df: int = config.TFIDF_MIN_DF,
) -> MovieRecommender:
    """Fit TF-IDF vectorizer on preprocessed movie soups and return MovieRecommender."""
    if movies_df is None or movies_df.empty:
        raise ValueError("Cannot train recommender on an empty movie DataFrame.")

    corpus = movies_df["soup"].fillna("").astype(str).tolist()
    effective_min_df = min_df if len(corpus) >= min_df else 1

    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        stop_words=config.TFIDF_STOP_WORDS,
        min_df=effective_min_df,
        sublinear_tf=True,
    )
    tfidf_matrix = vectorizer.fit_transform(corpus)
    return MovieRecommender(
        movies_df=movies_df,
        vectorizer=vectorizer,
        tfidf_matrix=tfidf_matrix,
        dataset_meta=dataset_meta,
    )


def recommend_similar(
    recommender: MovieRecommender,
    movie_id: int,
    top_n: int = config.DEFAULT_TOP_N,
) -> dict[str, Any]:
    """Module-level wrapper for MovieRecommender.recommend_similar."""
    return recommender.recommend_similar(movie_id=movie_id, top_n=top_n)


def recommend_from_favorites(
    recommender: MovieRecommender,
    movie_ids: list[int],
    top_n: int = config.DEFAULT_TOP_N,
) -> dict[str, Any]:
    """Module-level wrapper for MovieRecommender.recommend_from_favorites."""
    return recommender.recommend_from_favorites(movie_ids=movie_ids, top_n=top_n)


def get_movie_details(
    movies_df: pd.DataFrame,
    movie_id: int,
) -> dict[str, Any] | None:
    """Lookup movie metadata dictionary directly from a preprocessed DataFrame."""
    if movies_df is None or movies_df.empty:
        return None
    try:
        mid = int(movie_id)
    except (TypeError, ValueError):
        return None
    matches = movies_df[movies_df["movie_id"] == mid]
    if matches.empty:
        return None
    return matches.iloc[0].to_dict()
