"""CineMatch AI — Intelligent Movie Recommendation System (Streamlit App)."""

from __future__ import annotations

import html
import math
from typing import Any

import pandas as pd
import streamlit as st

import config
from src.components import (
    render_brand_header,
    render_ml_pipeline_diagram,
    render_movie_detail_panel,
    render_movie_grid,
    render_section_heading,
    render_stat_cards,
)
from src.data_loader import download_tmdb_dataset, load_movies
from src.database import WatchlistDatabase
from src.poster_service import get_poster_source
from src.preprocessing import (
    load_processed_movies,
    preprocess_movies,
    save_processed_movies,
)
from src.recommender import MovieRecommender, train_recommender
from src.search import get_all_genres, search_movies
from src.styles import inject_custom_css
from src.tmdb_service import fetch_tmdb_movie_details, search_tmdb_movies
from src.utils import format_rating

st.set_page_config(
    page_title="CineMatch AI — Intelligent Movie Recommendation System",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="collapsed",
)

TOP_NAV_PAGES = [
    "Home / Discover",
    "Search Movies",
    "AI Recommendations",
    "My Watchlist",
    "About / How It Works",
]


@st.cache_resource(show_spinner="Loading catalog and TF-IDF model...")
def get_recommender_engine(prefer_full: bool = True) -> tuple[MovieRecommender, dict[str, Any]]:
    """Load preprocessed data + cached model artifact, or auto-prepare on first run."""
    config.ensure_directories()

    raw_available = config.RAW_MOVIES_PATH.exists() and config.RAW_MOVIES_PATH.stat().st_size > 0
    desired_mode = "tmdb_5000" if (prefer_full and raw_available) else "demo"

    processed_df, meta = load_processed_movies()
    needs_rebuild = (
        processed_df is None
        or processed_df.empty
        or meta.get("dataset_mode") != desired_mode
    )

    if needs_rebuild:
        raw_df, meta = load_movies(prefer_full=prefer_full, auto_download=False)
        processed_df = preprocess_movies(raw_df)
        save_processed_movies(processed_df, meta)
        meta["processed_movie_count"] = int(len(processed_df))

    recommender = MovieRecommender.load(processed_df, dataset_meta=meta)
    if recommender is None:
        recommender = train_recommender(processed_df, dataset_meta=meta)
        recommender.save()

    return recommender, meta


@st.cache_resource
def get_watchlist_db() -> WatchlistDatabase:
    """Return initialized SQLite watchlist repository."""
    return WatchlistDatabase(config.DEFAULT_DB_PATH)


@st.cache_data(show_spinner=False)
def get_cached_diagnostics(_recommender: MovieRecommender, dataset_mode: str) -> dict[str, Any]:
    """Cache catalog diagnostics per dataset mode."""
    return _recommender.compute_evaluation_diagnostics(sample_top_n=5)


@st.cache_data(ttl=1800, show_spinner=False)
def _cached_tmdb_search(query: str, api_enabled: bool) -> dict[str, Any]:
    if not api_enabled or not query.strip():
        return {"enabled": False, "results": [], "error": None}
    return search_tmdb_movies(query=query.strip(), limit=8)


@st.cache_data(ttl=1800, show_spinner=False)
def _cached_tmdb_details(movie_id: int, api_enabled: bool) -> dict[str, Any] | None:
    if not api_enabled:
        return None
    return fetch_tmdb_movie_details(movie_id=int(movie_id))


def _resolve_movie(
    recommender: MovieRecommender,
    movie_id: int,
    tmdb_enabled: bool,
) -> dict[str, Any] | None:
    """Resolve movie metadata from local catalog first, then session/TMDB API."""
    local = recommender.get_movie_details(movie_id)
    if local is not None:
        return local

    ext_store: dict[int, dict[str, Any]] = st.session_state.setdefault("external_movies", {})
    cached = ext_store.get(int(movie_id))
    if cached is not None and (cached.get("cast_list") or cached.get("genres_list") or cached.get("runtime")):
        return cached

    if tmdb_enabled:
        fetched = _cached_tmdb_details(int(movie_id), tmdb_enabled)
        if fetched is not None:
            ext_store[int(movie_id)] = fetched
            return fetched

    return cached


def _init_session_state(default_movie_id: int) -> None:
    defaults: dict[str, Any] = {
        "active_page": "Home / Discover",
        "previous_page": "Home / Discover",
        "selected_movie_id": default_movie_id,
        "rec_source_movie_id": default_movie_id,
        "search_query": "",
        "search_genre": "All Genres",
        "search_sort": "relevance",
        "search_min_rating": 0.0,
        "search_year_range": None,
        "search_page": 1,
        "prefer_full_dataset": True,
        "runtime_tmdb_api_key": "",
        "top_n_recs": config.DEFAULT_TOP_N,
        "external_movies": {},
        "manual_tmdb_query": "",
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _navigate_to(page: str) -> None:
    current = st.session_state.get("active_page", "Home / Discover")
    if current != page:
        st.session_state["previous_page"] = current
    st.session_state["active_page"] = page


def _open_details(movie_id: int) -> None:
    st.session_state["selected_movie_id"] = int(movie_id)
    _navigate_to("Movie Details")


def _open_recommendations(movie_id: int) -> None:
    st.session_state["rec_source_movie_id"] = int(movie_id)
    st.session_state["selected_movie_id"] = int(movie_id)
    _navigate_to("AI Recommendations")


def _toggle_watchlist(movie: dict[str, Any], db: WatchlistDatabase) -> None:
    mid = int(movie["movie_id"])
    if db.is_in_watchlist(mid):
        db.remove_movie(mid)
    else:
        genres = ", ".join((movie.get("genres_list") or [])[:4])
        db.add_movie(
            movie_id=mid,
            title=str(movie.get("title", "")),
            release_year=movie.get("release_year"),
            genres_summary=genres,
        )


def _effective_tmdb_lookup_enabled() -> bool:
    session_key = str(st.session_state.get("runtime_tmdb_api_key", "") or "").strip()
    if session_key:
        import os

        os.environ["TMDB_API_KEY"] = session_key
        return True
    return config.get_tmdb_api_key() is not None


def render_sidebar_settings(dataset_meta: dict[str, Any], watchlist_count: int) -> None:
    """Keep sidebar focused on dataset mode and optional API configuration."""
    with st.sidebar:
        st.markdown("### Settings")

        is_demo = bool(dataset_meta.get("is_demo", False))
        if is_demo:
            st.info(f"Demo Mode ({dataset_meta.get('processed_movie_count', 0)} sample titles)")
        else:
            st.caption(
                f"Full TMDB 5000 active ({dataset_meta.get('processed_movie_count', 0):,} titles)"
            )

        raw_exists = config.RAW_MOVIES_PATH.exists() and config.RAW_CREDITS_PATH.exists()
        if raw_exists:
            mode_toggle = st.toggle(
                "Use Full TMDB 5000 Dataset",
                value=bool(st.session_state["prefer_full_dataset"]),
                help="Toggle off to preview the bundled 35-movie demo subset.",
            )
            if mode_toggle != st.session_state["prefer_full_dataset"]:
                st.session_state["prefer_full_dataset"] = mode_toggle
                st.rerun()
        else:
            if st.button("Download TMDB 5000 Dataset", use_container_width=True):
                with st.spinner("Downloading TMDB 5000 CSVs into data/raw/..."):
                    ok, msg = download_tmdb_dataset()
                if ok:
                    st.success(msg)
                    st.cache_resource.clear()
                    st.rerun()
                else:
                    st.error(msg)

        st.markdown("---")
        st.markdown("**TMDB API Key**")
        configured_key = config.get_tmdb_api_key()
        if configured_key and not st.session_state.get("runtime_tmdb_api_key"):
            st.caption("Active via `.env` or secrets.")
        api_input = st.text_input(
            "Override key (optional)",
            value=st.session_state.get("runtime_tmdb_api_key", ""),
            type="password",
        )
        if api_input != st.session_state.get("runtime_tmdb_api_key", ""):
            st.session_state["runtime_tmdb_api_key"] = api_input.strip()

        st.markdown("---")
        st.caption(f"SQLite watchlist: {watchlist_count} title(s)")


def render_home_page(
    recommender: MovieRecommender,
    dataset_meta: dict[str, Any],
    db: WatchlistDatabase,
    saved_ids: set[int],
    tmdb_enabled: bool,
) -> None:
    """Render clean, poster-first Discover page."""
    df = recommender.movies_df
    all_genres = get_all_genres(df)

    if dataset_meta.get("is_demo"):
        st.info(
            "Running in **Demo Mode** (35 sample titles). Add `tmdb_5000_movies.csv` and "
            "`tmdb_5000_credits.csv` to `data/raw/` or open Settings in the sidebar to download the full catalog."
        )

    with st.form("home_search_form", clear_on_submit=False):
        q_col, btn_col = st.columns([4.2, 1.3])
        with q_col:
            home_query = st.text_input(
                "Search movies",
                value=st.session_state.get("search_query", ""),
                placeholder="Search any movie (local TMDB 5000 catalog or live TMDB API)...",
                label_visibility="collapsed",
            )
        with btn_col:
            submitted = st.form_submit_button("Search catalog", type="primary", use_container_width=True)
        if submitted:
            st.session_state["search_query"] = home_query.strip()
            st.session_state["manual_tmdb_query"] = ""
            st.session_state["search_page"] = 1
            _navigate_to("Search Movies")
            st.rerun()

    # Hero Spotlight
    hero_candidates = df[df["overview"].str.len() > 40]
    if hero_candidates.empty:
        hero_candidates = df
    if "popularity" in hero_candidates.columns and hero_candidates["popularity"].notna().any():
        hero_row = hero_candidates.sort_values("popularity", ascending=False).iloc[0]
    else:
        hero_row = hero_candidates.iloc[0]

    hero_movie = hero_row.to_dict()
    hero_id = int(hero_movie["movie_id"])
    hero_poster, _ = get_poster_source(hero_movie, enable_tmdb_lookup=tmdb_enabled)
    hero_genres = " · ".join((hero_movie.get("genres_list") or [])[:4])
    hero_rating = format_rating(hero_movie.get("vote_average"), hero_movie.get("vote_count"))
    hero_overview = str(hero_movie.get("overview", "") or "")
    if len(hero_overview) > 250:
        hero_overview = hero_overview[:247].rstrip() + "..."
    hero_fact = (
        f"{recommender.num_movies:,} catalog titles · {len(all_genres)} genres · "
        f"{recommender.num_features:,}-term TF-IDF index"
    )

    h_left, h_right = st.columns([2.4, 1], gap="large")
    with h_left:
        st.markdown(
            "\n".join(
                line.strip()
                for line in f"""
                <div class="cm-hero">
                    <div class="cm-hero-fact">{html.escape(hero_fact)}</div>
                    <h2 class="cm-hero-title">{html.escape(str(hero_movie['title']))}</h2>
                    <div class="cm-hero-meta">
                        {html.escape(hero_genres)} &nbsp;|&nbsp; {html.escape(hero_rating)}
                    </div>
                    <p class="cm-hero-overview">{html.escape(hero_overview)}</p>
                </div>
                """.splitlines()
                if line.strip()
            ),
            unsafe_allow_html=True,
        )
        hb1, hb2 = st.columns(2, gap="medium")
        with hb1:
            if st.button("Find similar films", key="hero_similar", type="primary", use_container_width=True):
                _open_recommendations(hero_id)
                st.rerun()
        with hb2:
            if st.button("Open details", key="hero_details", use_container_width=True):
                _open_details(hero_id)
                st.rerun()
    with h_right:
        st.markdown(
            f'<div class="cm-poster-wrap" style="max-width:230px; margin: 0 auto;"><img src="{hero_poster}" alt="{html.escape(str(hero_movie["title"]))} poster" /></div>',
            unsafe_allow_html=True,
        )

    # Personalized Watchlist Picks (when saved items exist)
    ordered_saved_ids = db.get_watchlist_ids()
    if ordered_saved_ids:
        pers = recommender.recommend_from_favorites(
            ordered_saved_ids,
            top_n=4,
            external_movies=st.session_state.get("external_movies", {}),
        )
        if pers["recommendations"]:
            render_section_heading(
                "Recommended from your watchlist",
                "Ranked by cosine similarity to your saved films (saved titles excluded).",
            )
            render_movie_grid(
                pers["recommendations"],
                key_prefix="home_pers",
                saved_ids=saved_ids,
                on_open_details=_open_details,
                on_find_similar=_open_recommendations,
                on_toggle_watchlist=lambda m: _toggle_watchlist(m, db),
                enable_tmdb_lookup=tmdb_enabled,
                show_similarity=True,
                columns_per_row=4,
            )

    # Genre Filter Strip
    render_section_heading(
        "Browse by genre",
        "Filter the catalog by genre tag.",
    )
    popular_genres = [
        g for g in ["Action", "Adventure", "Science Fiction", "Comedy", "Drama", "Thriller", "Animation", "Crime"]
        if g in all_genres
    ] or all_genres[:8]
    for row_start in range(0, len(popular_genres), 4):
        row_genres = popular_genres[row_start : row_start + 4]
        g_cols = st.columns(4, gap="small")
        for col, genre_name in zip(g_cols, row_genres):
            with col:
                if st.button(genre_name, key=f"home_genre_{genre_name}", use_container_width=True):
                    st.session_state["search_query"] = ""
                    st.session_state["search_genre"] = genre_name
                    st.session_state["search_page"] = 1
                    _navigate_to("Search Movies")
                    st.rerun()

    # Popular in Catalog
    if "popularity" in df.columns and df["popularity"].notna().any():
        render_section_heading(
            "Popular in catalog",
            "Ordered by recorded TMDB popularity.",
        )
        pop_df = df.sort_values("popularity", ascending=False).head(8)
        render_movie_grid(
            pop_df.to_dict(orient="records"),
            key_prefix="home_pop",
            saved_ids=saved_ids,
            on_open_details=_open_details,
            on_find_similar=_open_recommendations,
            on_toggle_watchlist=lambda m: _toggle_watchlist(m, db),
            enable_tmdb_lookup=tmdb_enabled,
            show_similarity=False,
            columns_per_row=4,
        )


def render_search_page(
    recommender: MovieRecommender,
    db: WatchlistDatabase,
    saved_ids: set[int],
    tmdb_enabled: bool,
) -> None:
    """Render Search & Metadata Filter page with automatic live TMDB API fallback."""
    df = recommender.movies_df
    render_section_heading(
        "Search catalog",
        "Matches local TMDB 5000 titles and falls back to live TMDB API when a film is missing.",
    )

    all_genres = ["All Genres"] + get_all_genres(df)
    if st.session_state["search_genre"] not in all_genres:
        st.session_state["search_genre"] = "All Genres"

    valid_years = df["release_year"].dropna().astype(int)
    has_years = not valid_years.empty
    min_avail_year = int(valid_years.min()) if has_years else 1900
    max_avail_year = int(valid_years.max()) if has_years else 2025

    c1, c2, c3 = st.columns([2.4, 1.2, 1.1])
    with c1:
        query_val = st.text_input(
            "Title search",
            value=st.session_state.get("search_query", ""),
            placeholder="Type any movie title (e.g., Avatar, Oppenheimer, Dune)...",
        )
    with c2:
        genre_val = st.selectbox(
            "Genre",
            options=all_genres,
            index=all_genres.index(st.session_state["search_genre"]),
        )
    with c3:
        sort_options = ["relevance", "popularity", "rating", "year", "title"]
        sort_labels = {
            "relevance": "Relevance",
            "popularity": "Popularity",
            "rating": "TMDB Rating",
            "year": "Release Year",
            "title": "Title (A-Z)",
        }
        sort_val = st.selectbox(
            "Sort",
            options=sort_options,
            index=sort_options.index(st.session_state.get("search_sort", "relevance")),
            format_func=lambda x: sort_labels[x],
        )

    with st.expander("Year, rating, and reset filters", expanded=False):
        f1, f2, f3 = st.columns([2, 1.5, 1])
        with f1:
            if has_years and min_avail_year < max_avail_year:
                saved_yr = st.session_state.get("search_year_range")
                if (
                    not saved_yr
                    or saved_yr[0] < min_avail_year
                    or saved_yr[1] > max_avail_year
                ):
                    saved_yr = (min_avail_year, max_avail_year)
                year_range = st.slider(
                    "Release year",
                    min_value=min_avail_year,
                    max_value=max_avail_year,
                    value=saved_yr,
                )
            else:
                year_range = None
        with f2:
            min_rating = st.slider(
                "Minimum TMDB rating",
                min_value=0.0,
                max_value=9.0,
                value=float(st.session_state.get("search_min_rating", 0.0)),
                step=0.5,
            )
        with f3:
            st.markdown("<div style='height:1.65rem'></div>", unsafe_allow_html=True)
            if st.button("Reset filters", use_container_width=True):
                st.session_state["search_query"] = ""
                st.session_state["search_genre"] = "All Genres"
                st.session_state["search_sort"] = "relevance"
                st.session_state["search_min_rating"] = 0.0
                st.session_state["search_year_range"] = (min_avail_year, max_avail_year)
                st.session_state["manual_tmdb_query"] = ""
                st.session_state["search_page"] = 1
                st.rerun()

    if (
        query_val != st.session_state["search_query"]
        or genre_val != st.session_state["search_genre"]
        or sort_val != st.session_state["search_sort"]
        or min_rating != st.session_state["search_min_rating"]
        or year_range != st.session_state["search_year_range"]
    ):
        st.session_state["search_page"] = 1

    st.session_state["search_query"] = query_val
    st.session_state["search_genre"] = genre_val
    st.session_state["search_sort"] = sort_val
    st.session_state["search_min_rating"] = min_rating
    st.session_state["search_year_range"] = year_range

    min_yr = year_range[0] if year_range else None
    max_yr = year_range[1] if year_range else None
    apply_year_filter = (
        year_range is not None
        and (year_range[0] > min_avail_year or year_range[1] < max_avail_year)
    )

    search_out = search_movies(
        df,
        query=query_val,
        genre=genre_val,
        min_year=min_yr if apply_year_filter else None,
        max_year=max_yr if apply_year_filter else None,
        min_rating=min_rating if min_rating > 0 else None,
        sort_by=sort_val,
    )

    results_df: pd.DataFrame = search_out["results"]
    total_matches: int = search_out["total_matches"]
    match_mode: str = search_out["match_mode"]
    suggestions: list[str] = search_out["did_you_mean"]

    def _render_live_tmdb_results(clean_q: str, auto_triggered: bool) -> None:
        if not clean_q:
            return
        if not tmdb_enabled:
            st.caption(
                "Add a TMDB API key in `.env` or Settings to search live TMDB titles outside the local dataset."
            )
            return

        with st.spinner(f"Fetching live TMDB results for \"{clean_q}\"..."):
            api_out = _cached_tmdb_search(clean_q, tmdb_enabled)

        if api_out.get("error"):
            st.warning(api_out["error"])
            return

        local_ids = set(df["movie_id"].astype(int).tolist())
        api_results = [
            item for item in api_out.get("results", [])
            if int(item["movie_id"]) not in local_ids
        ]
        if not api_results:
            if auto_triggered:
                st.caption("No additional titles were found on TMDB API for this query.")
            return

        ext_store = st.session_state.setdefault("external_movies", {})
        for item in api_results:
            mid = int(item["movie_id"])
            if mid not in ext_store:
                ext_store[mid] = item

        render_section_heading(
            "Live TMDB API results",
            f"Titles matching \"{clean_q}\" retrieved directly from TMDB.",
        )
        render_movie_grid(
            api_results,
            key_prefix="search_tmdb_api",
            saved_ids=saved_ids,
            on_open_details=_open_details,
            on_find_similar=_open_recommendations,
            on_toggle_watchlist=lambda m: _toggle_watchlist(m, db),
            enable_tmdb_lookup=tmdb_enabled,
            show_similarity=False,
            columns_per_row=4,
        )

    if total_matches == 0:
        if query_val.strip():
            _render_live_tmdb_results(query_val.strip(), auto_triggered=True)
        else:
            st.warning(f"No movies matched `{genre_val}` with the active filters.")

        if suggestions:
            st.markdown("**Closest local catalog titles**")
            s_cols = st.columns(len(suggestions))
            for col, sugg in zip(s_cols, suggestions):
                with col:
                    if st.button(sugg, key=f"sugg_{sugg}", use_container_width=True):
                        st.session_state["search_query"] = sugg
                        st.session_state["search_genre"] = "All Genres"
                        st.session_state["search_page"] = 1
                        st.rerun()
        return

    if match_mode == "fuzzy" and query_val.strip():
        _render_live_tmdb_results(query_val.strip(), auto_triggered=True)
        st.markdown("---")
        st.caption(f"Closest local fuzzy matches for \"{query_val}\":")

    page_size = 12
    total_pages = max(1, math.ceil(total_matches / page_size))
    current_page = max(1, min(int(st.session_state.get("search_page", 1)), total_pages))
    st.session_state["search_page"] = current_page

    start_idx = (current_page - 1) * page_size
    end_idx = min(start_idx + page_size, total_matches)

    st.caption(
        f"Showing **{start_idx + 1}–{end_idx}** of **{total_matches:,}** local match(es) "
        f"(Page {current_page} of {total_pages})."
    )

    page_records = results_df.iloc[start_idx:end_idx].to_dict(orient="records")
    render_movie_grid(
        page_records,
        key_prefix=f"search_p{current_page}",
        saved_ids=saved_ids,
        on_open_details=_open_details,
        on_find_similar=_open_recommendations,
        on_toggle_watchlist=lambda m: _toggle_watchlist(m, db),
        enable_tmdb_lookup=tmdb_enabled,
        show_similarity=False,
        columns_per_row=4,
    )

    if total_pages > 1:
        p1, p2, p3 = st.columns([1, 2, 1])
        with p1:
            if st.button("← Previous", disabled=current_page <= 1, use_container_width=True):
                st.session_state["search_page"] = current_page - 1
                st.rerun()
        with p2:
            st.markdown(
                f"<div style='text-align:center; padding-top:0.55rem; color:#A1A1AA;'>Page {current_page} / {total_pages}</div>",
                unsafe_allow_html=True,
            )
        with p3:
            if st.button("Next →", disabled=current_page >= total_pages, use_container_width=True):
                st.session_state["search_page"] = current_page + 1
                st.rerun()

    clean_q = query_val.strip()
    if clean_q and tmdb_enabled and match_mode != "fuzzy":
        if st.session_state.get("manual_tmdb_query") == clean_q:
            _render_live_tmdb_results(clean_q, auto_triggered=False)
        else:
            st.markdown("---")
            if st.button(
                f"Search live TMDB API for \"{clean_q}\"",
                key="btn_manual_tmdb_search",
            ):
                st.session_state["manual_tmdb_query"] = clean_q
                st.rerun()


def render_movie_details_page(
    recommender: MovieRecommender,
    db: WatchlistDatabase,
    saved_ids: set[int],
    tmdb_enabled: bool,
) -> None:
    """Render contextual Movie Details view with preserved Back navigation."""
    prev_page = st.session_state.get("previous_page", "Search Movies")
    if prev_page == "Movie Details":
        prev_page = "Search Movies"

    back_labels = {
        "Home / Discover": "Discover",
        "Search Movies": "Search",
        "AI Recommendations": "AI Match",
        "My Watchlist": "Watchlist",
        "About / How It Works": "About",
    }
    if st.button(f"← Back to {back_labels.get(prev_page, prev_page)}"):
        _navigate_to(prev_page)
        st.rerun()

    movie_id = int(st.session_state.get("selected_movie_id", recommender.movie_ids[0]))
    with st.spinner("Loading movie details..."):
        movie = _resolve_movie(recommender, movie_id, tmdb_enabled)
    if movie is None:
        st.error("Selected movie could not be found in the dataset or TMDB API.")
        return

    render_movie_detail_panel(
        movie=movie,
        is_saved=movie_id in saved_ids,
        on_toggle_watchlist=lambda m: _toggle_watchlist(m, db),
        on_find_similar=_open_recommendations,
        enable_tmdb_lookup=tmdb_enabled,
    )


def render_ai_recommendations_page(
    recommender: MovieRecommender,
    db: WatchlistDatabase,
    saved_ids: set[int],
    tmdb_enabled: bool,
) -> None:
    """Render AI Recommendations page powered by TF-IDF + cosine similarity."""
    render_section_heading(
        "AI similar films",
        "On-demand sparse cosine similarity across genres, director, cast, keywords, and plot overview.",
    )

    df = recommender.movies_df
    if "popularity" in df.columns and df["popularity"].notna().any():
        ordered = df.sort_values("popularity", ascending=False)
    else:
        ordered = df

    options_ids = ordered["movie_id"].astype(int).tolist()
    id_to_label: dict[int, str] = {}
    for _, r in ordered.iterrows():
        yr = r.get("release_year")
        yr_s = f" ({int(yr)})" if yr is not None and yr == yr else ""
        id_to_label[int(r["movie_id"])] = f"{r['title']}{yr_s}"

    current_src_id = int(st.session_state.get("rec_source_movie_id", options_ids[0]))
    external_source = None
    if current_src_id not in id_to_label:
        external_source = _resolve_movie(recommender, current_src_id, tmdb_enabled)
        if external_source is None:
            current_src_id = options_ids[0]

    sel_col, n_col = st.columns([3, 1.2])
    with sel_col:
        if external_source is not None:
            yr = external_source.get("release_year")
            yr_s = f" ({int(yr)})" if yr is not None and yr == yr else ""
            ext_label = f"[TMDB API] {external_source['title']}{yr_s}"
            ext_options = [current_src_id] + options_ids
            ext_map = {current_src_id: ext_label, **id_to_label}
            chosen_id = st.selectbox(
                "Source movie",
                options=ext_options,
                index=0,
                format_func=lambda mid: ext_map.get(mid, str(mid)),
            )
        else:
            chosen_id = st.selectbox(
                "Source movie",
                options=options_ids,
                index=options_ids.index(current_src_id),
                format_func=lambda mid: id_to_label.get(mid, str(mid)),
            )
    with n_col:
        top_n = st.slider(
            "Matches",
            min_value=config.MIN_TOP_N,
            max_value=config.MAX_TOP_N,
            value=int(st.session_state.get("top_n_recs", config.DEFAULT_TOP_N)),
        )

    st.session_state["rec_source_movie_id"] = int(chosen_id)
    st.session_state["top_n_recs"] = int(top_n)

    with st.spinner("Computing TF-IDF cosine similarity..."):
        if external_source is not None and int(chosen_id) == current_src_id:
            result = recommender.recommend_similar_for_movie(external_source, top_n=top_n)
        else:
            result = recommender.recommend_similar(chosen_id, top_n=top_n)

    if not result["found"]:
        st.error(result["message"])
        return

    src = result["source_movie"]
    src_poster, _ = get_poster_source(src, enable_tmdb_lookup=tmdb_enabled)
    src_genres = ", ".join(src.get("genres_list", []) or []) or "N/A"
    src_director = src.get("director") or "N/A"

    sc1, sc2 = st.columns([0.85, 3.5], gap="medium")
    with sc1:
        st.markdown(
            f'<div class="cm-poster-wrap" style="max-width:140px;"><img src="{src_poster}" alt="{html.escape(src["title"])} poster" /></div>',
            unsafe_allow_html=True,
        )
    with sc2:
        st.markdown(f"### {src['title']}")
        st.markdown(f"**Genres:** {src_genres} &nbsp;|&nbsp; **Director:** {src_director}")
        if src.get("overview"):
            st.write(src["overview"][:280] + ("..." if len(src["overview"]) > 280 else ""))
        if st.button("Open source details", key=f"rec_open_src_{chosen_id}"):
            _open_details(chosen_id)
            st.rerun()

    if result.get("has_limited_metadata"):
        st.warning(result["message"])
    else:
        st.caption(
            "Cosine scores in [0, 1] measure metadata vector alignment, not predicted enjoyment probability."
        )

    recs = result["recommendations"]
    if not recs:
        st.info("No candidate recommendations were found in the active catalog.")
        return

    render_movie_grid(
        recs,
        key_prefix=f"ai_rec_{chosen_id}",
        saved_ids=saved_ids,
        on_open_details=_open_details,
        on_find_similar=_open_recommendations,
        on_toggle_watchlist=lambda m: _toggle_watchlist(m, db),
        enable_tmdb_lookup=tmdb_enabled,
        show_similarity=True,
        columns_per_row=4,
    )


def render_watchlist_page(
    recommender: MovieRecommender,
    db: WatchlistDatabase,
    tmdb_enabled: bool,
) -> None:
    """Render My Watchlist page backed by SQLite + personalized ML recommendations."""
    render_section_heading(
        "My watchlist",
        "Saved titles persist locally in SQLite and generate personalized TF-IDF profile recommendations.",
    )

    saved_items = db.get_watchlist_items()
    saved_ids_ordered = [int(item["movie_id"]) for item in saved_items]
    saved_ids_set = set(saved_ids_ordered)

    if not saved_items:
        st.info("Your watchlist is empty.")
        st.write("Save any title from Discover, Search, or Details to unlock personalized recommendations.")
        if st.button("Search catalog", type="primary"):
            _navigate_to("Search Movies")
            st.rerun()
        return

    head_l, head_r = st.columns([3.2, 1])
    with head_l:
        st.markdown(f"**{len(saved_items)} saved title(s)**")
    with head_r:
        if st.button("Clear watchlist", use_container_width=True):
            db.clear_watchlist()
            st.rerun()

    hydrated_movies: list[dict[str, Any]] = []
    missing_from_active_catalog: list[dict[str, Any]] = []
    for row in saved_items:
        mid = int(row["movie_id"])
        details = _resolve_movie(recommender, mid, tmdb_enabled)
        if details is not None:
            hydrated_movies.append(details)
        else:
            missing_from_active_catalog.append(row)

    if hydrated_movies:
        render_movie_grid(
            hydrated_movies,
            key_prefix="wl_saved",
            saved_ids=saved_ids_set,
            on_open_details=_open_details,
            on_find_similar=_open_recommendations,
            on_toggle_watchlist=lambda m: _toggle_watchlist(m, db),
            enable_tmdb_lookup=tmdb_enabled,
            show_similarity=False,
            columns_per_row=4,
        )

    if missing_from_active_catalog:
        st.warning("Some saved titles are not in the active demo subset:")
        for item in missing_from_active_catalog:
            c1, c2 = st.columns([4, 1])
            c1.write(f"• **{item['title']}** (ID: {item['movie_id']})")
            if c2.button("Remove", key=f"wl_rm_missing_{item['movie_id']}"):
                db.remove_movie(int(item["movie_id"]))
                st.rerun()

    st.markdown("---")
    render_section_heading(
        "Personalized recommendations",
        "Averaged TF-IDF profile from your saved titles (saved titles excluded).",
    )
    pers = recommender.recommend_from_favorites(
        saved_ids_ordered,
        top_n=8,
        external_movies=st.session_state.get("external_movies", {}),
    )
    if pers["recommendations"]:
        render_movie_grid(
            pers["recommendations"],
            key_prefix="wl_pers",
            saved_ids=saved_ids_set,
            on_open_details=_open_details,
            on_find_similar=_open_recommendations,
            on_toggle_watchlist=lambda m: _toggle_watchlist(m, db),
            enable_tmdb_lookup=tmdb_enabled,
            show_similarity=True,
            columns_per_row=4,
        )

    st.caption(
        "SQLite (`data/watchlist.db`) persists locally across browser refreshes and restarts; "
        "ephemeral cloud containers require an external database for durable multi-user storage."
    )


def render_about_page(
    recommender: MovieRecommender,
    dataset_meta: dict[str, Any],
) -> None:
    """Render About / Architecture / ML Methodology and Evaluation diagnostics."""
    render_section_heading(
        "How CineMatch AI works",
        "Content-based recommendation architecture, TF-IDF vectorization, and live catalog diagnostics.",
    )

    tab_overview, tab_ml, tab_eval = st.tabs(
        ["Architecture", "ML Methodology", "Model Evaluation"]
    )

    with tab_overview:
        render_ml_pipeline_diagram()
        st.markdown(
            """
            ### Overview
            **CineMatch AI** recommends movies from structured metadata and plot descriptions without
            requiring paid APIs, external databases, or historical user rating logs. When a title is
            missing from the local TMDB 5000 dataset and a TMDB API key is configured, it fetches live
            metadata from TMDB and matches it against the local TF-IDF index.

            ### Tech Stack
            - **Interface:** Streamlit + monochrome CSS (`#050505` / `#FFFFFF`)
            - **ML Engine:** scikit-learn (`TfidfVectorizer`, `cosine_similarity`), SciPy CSR matrices, NumPy
            - **Data & Caching:** Pandas, PyArrow Parquet, Joblib, `@st.cache_resource` / `@st.cache_data`
            - **Persistence:** SQLite (`data/watchlist.db` keyed by numeric `movie_id`)
            - **Testing:** `pytest` offline unit and integration suite
            """
        )

    with tab_ml:
        st.markdown(
            """
            ### Weighted Feature Engineering
            - Raw `tmdb_5000_movies.csv` and `tmdb_5000_credits.csv` are merged on `movie_id` and deduplicated.
            - JSON fields (`genres`, `keywords`, `cast`, `crew`) are parsed safely with `json.loads` / `ast.literal_eval`.
            - Multi-word names (`Science Fiction` → `sciencefiction`, `James Cameron` → `jamescameron`) are
              collapsed into single tokens so distinct entities never collide on common first names.
            - Weighted soup combines genres (`3x`), director (`3x`), top 4 cast (`2x`), top 8 keywords (`2x`),
              and overview/tagline (`1x`).

            ### TF-IDF & On-Demand Cosine Similarity
            """
        )
        st.latex(r"\text{tfidf}(t, d) = (1 + \log(\text{tf}(t, d))) \cdot \log\left(\frac{1 + N}{1 + \text{df}(t)}\right)")
        st.latex(r"\text{similarity}(A, B) = \frac{A \cdot B}{\|A\|\|B\|}")
        st.markdown(
            """
            Rather than allocating an $N \\times N$ dense similarity matrix, CineMatch AI computes $1 \\times N$
            cosine similarity on demand against the sparse CSR matrix. Watchlist personalization averages
            the L2-normalized vectors of saved titles into a centroid preference vector and excludes already-saved films.
            """
        )

    with tab_eval:
        diag = get_cached_diagnostics(recommender, str(dataset_meta.get("dataset_mode", "unknown")))
        n_rows, n_cols = diag["tfidf_dimensions"]

        st.info(
            f"Active dataset: **{dataset_meta.get('source_label', 'Unknown')}**. "
            "Metrics below are measured directly from the active catalog."
        )

        render_stat_cards(
            [
                ("Usable Movies", f"{diag['num_movies']:,}"),
                ("Unique Genres", f"{diag['num_genres']}"),
                ("TF-IDF Matrix", f"{n_rows:,} × {n_cols:,}"),
                ("Matrix Sparsity", f"{diag['matrix_sparsity_pct']}%"),
            ]
        )

        st.markdown("#### Proxy Diagnostics (Non-Ground-Truth)")
        st.caption(
            "Because TMDB 5000 contains metadata without user interaction logs, offline precision/recall "
            "cannot be claimed. Below are proxy diagnostics on top-5 similarity outputs for sample titles:"
        )
        d1, d2, d3 = st.columns(3)
        d1.metric(
            "Proxy Genre Overlap (Top-5)",
            f"{diag['proxy_mean_genre_overlap']}%" if diag["proxy_mean_genre_overlap"] is not None else "N/A",
        )
        d2.metric(
            "Proxy Mean Genre Diversity",
            f"{diag['proxy_mean_genre_diversity']} genres" if diag["proxy_mean_genre_diversity"] is not None else "N/A",
        )
        d3.metric(
            "Limited-Metadata Movies",
            f"{diag['limited_metadata_count']}",
        )

        st.markdown("#### Sample Cosine Similarity Queries")
        for sample in diag["sample_queries"]:
            with st.expander(f"{sample['title']} ({sample['genres'] or 'No genres'})"):
                if sample["top_recommendations"]:
                    st.dataframe(
                        pd.DataFrame(sample["top_recommendations"]),
                        use_container_width=True,
                        hide_index=True,
                    )

        st.markdown(
            """
            #### Limitations & Future Scope
            - **Cold Start:** Single-movie recommendations work immediately; personalized watchlist picks activate once at least one movie is saved.
            - **Lexical Matching:** TF-IDF matches exact unigrams/bigrams; dense sentence-transformer embeddings can improve semantic recall.
            - **No Collaborative Logs:** Future versions with user ratings could combine content similarity with collaborative filtering.
            """
        )


def main() -> None:
    inject_custom_css()
    db = get_watchlist_db()

    prefer_full = bool(st.session_state.get("prefer_full_dataset", True))
    try:
        recommender, dataset_meta = get_recommender_engine(prefer_full=prefer_full)
    except Exception as exc:
        st.error(f"Failed to initialize CineMatch AI engine: {exc}")
        st.stop()

    default_id = recommender.movie_ids[0]
    _init_session_state(default_movie_id=default_id)

    saved_ids_list = db.get_watchlist_ids()
    saved_ids_set = set(saved_ids_list)
    tmdb_enabled = _effective_tmdb_lookup_enabled()

    render_sidebar_settings(dataset_meta=dataset_meta, watchlist_count=len(saved_ids_set))
    render_brand_header(
        dataset_meta=dataset_meta,
        watchlist_count=len(saved_ids_set),
        tmdb_enabled=tmdb_enabled,
    )

    short_labels = {
        "Home / Discover": "Discover",
        "Search Movies": "Search",
        "AI Recommendations": "AI Match",
        "My Watchlist": f"Watchlist ({len(saved_ids_set)})",
        "About / How It Works": "About",
    }
    nav_cols = st.columns(len(TOP_NAV_PAGES), gap="small")
    for col, nav_page in zip(nav_cols, TOP_NAV_PAGES):
        with col:
            is_current = st.session_state["active_page"] == nav_page
            if st.button(
                short_labels[nav_page],
                key=f"top_nav_{nav_page}",
                type="primary" if is_current else "secondary",
                use_container_width=True,
            ):
                _navigate_to(nav_page)
                st.rerun()

    page = st.session_state["active_page"]
    if page == "Home / Discover":
        render_home_page(recommender, dataset_meta, db, saved_ids_set, tmdb_enabled)
    elif page == "Search Movies":
        render_search_page(recommender, db, saved_ids_set, tmdb_enabled)
    elif page == "Movie Details":
        render_movie_details_page(recommender, db, saved_ids_set, tmdb_enabled)
    elif page == "AI Recommendations":
        render_ai_recommendations_page(recommender, db, saved_ids_set, tmdb_enabled)
    elif page == "My Watchlist":
        render_watchlist_page(recommender, db, tmdb_enabled)
    else:
        render_about_page(recommender, dataset_meta)

    st.markdown(
        '<footer class="cm-footer"><span>CineMatch AI</span><span>Film metadata &amp; posters courtesy of TMDB &middot; Local SQLite watchlist</span></footer>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
