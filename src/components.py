"""Clean monochrome UI rendering components for CineMatch AI."""

from __future__ import annotations

import html
from typing import Any, Callable

import streamlit as st

from src.poster_service import get_poster_source, prefetch_posters
from src.utils import format_rating, format_runtime, language_display_name


def _compact_html(raw: str) -> str:
    """Strip line indentation so Markdown never treats nested HTML as a code block."""
    return "\n".join(line.strip() for line in raw.splitlines() if line.strip())


def render_brand_header(
    dataset_meta: dict[str, Any],
    watchlist_count: int,
    tmdb_enabled: bool = False,
) -> None:
    """Render minimal monochrome top bar."""
    is_demo = bool(dataset_meta.get("is_demo", False))
    pill_cls = "demo" if is_demo else "full"
    pill_text = (
        "Demo Subset (35)"
        if is_demo
        else f"TMDB 5000 ({dataset_meta.get('processed_movie_count', 0):,})"
    )
    poster_text = "TMDB API Connected" if tmdb_enabled else "Offline Catalog"

    st.markdown(
        _compact_html(
            f"""
            <div class="cm-topbar">
                <div>
                    <h1 class="cm-brand-title">CineMatch AI</h1>
                    <p class="cm-brand-tagline">Discover films matched by plot, cast, and direction.</p>
                </div>
                <div class="cm-pill-group">
                    <span class="cm-status-pill {pill_cls}">{html.escape(pill_text)}</span>
                    <span class="cm-status-pill">{html.escape(poster_text)}</span>
                    <span class="cm-status-pill">Watchlist {watchlist_count}</span>
                </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


def render_stat_cards(stats: list[tuple[str, str]]) -> None:
    """Render responsive row of monochrome metric stat cards."""
    cols = st.columns(len(stats))
    for col, (label, value) in zip(cols, stats):
        with col:
            st.markdown(
                _compact_html(
                    f"""
                    <div class="cm-stat-card">
                        <div class="cm-stat-label">{html.escape(label)}</div>
                        <div class="cm-stat-value">{html.escape(value)}</div>
                    </div>
                    """
                ),
                unsafe_allow_html=True,
            )


def render_section_heading(title: str, subtitle: str = "") -> None:
    """Render consistent section heading and optional subtitle."""
    sub_html = (
        f'<p class="cm-section-sub">{html.escape(subtitle)}</p>' if subtitle else ""
    )
    st.markdown(
        f'<h2 class="cm-section-title">{html.escape(title)}</h2>{sub_html}',
        unsafe_allow_html=True,
    )


def render_ml_pipeline_diagram() -> None:
    """Render a monochrome 3-lane processor diagram for the recommendation pipeline."""
    st.markdown(
        _compact_html(
            """
            <div class="cm-diagram-card">
                <div class="cm-diagram-grid">
                    <div class="cm-diag-node">
                        <div class="cm-diag-title">Film Metadata</div>
                        <div class="cm-diag-sub">TMDB 5000 CSV or live TMDB API title</div>
                    </div>
                    <div class="cm-diag-arrow">&#8594;</div>
                    <div class="cm-diag-node core">
                        <div class="cm-diag-title">Weighted Soup &amp; TF-IDF</div>
                        <div class="cm-diag-sub">10,000 unigrams &amp; bigrams in sparse CSR space</div>
                    </div>
                    <div class="cm-diag-arrow">&#8594;</div>
                    <div class="cm-diag-lanes">
                        <div class="cm-diag-lane"><span class="cm-diag-dot"></span><span>Genres &amp; Director (3x weight)</span></div>
                        <div class="cm-diag-lane"><span class="cm-diag-dot"></span><span>Top Cast &amp; Keywords (2x weight)</span></div>
                        <div class="cm-diag-lane"><span class="cm-diag-dot"></span><span>Plot Overview &amp; Tagline (1x)</span></div>
                    </div>
                    <div class="cm-diag-arrow">&#8594;</div>
                    <div class="cm-diag-node core">
                        <div class="cm-diag-title">Cosine Ranker</div>
                        <div class="cm-diag-sub">On-demand 1&times;N sparse similarity &amp; centroid profile</div>
                    </div>
                </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


def render_movie_card(
    movie: dict[str, Any],
    key_prefix: str,
    is_saved: bool,
    on_open_details: Callable[[int], None],
    on_find_similar: Callable[[int], None],
    on_toggle_watchlist: Callable[[dict[str, Any]], None],
    enable_tmdb_lookup: bool = True,
    show_similarity: bool = False,
) -> None:
    """Render a borderless poster-first movie card with clean 2-button actions."""
    movie_id = int(movie["movie_id"])
    title = str(movie.get("title", "Untitled"))
    year = movie.get("release_year")
    year_str = str(int(year)) if year is not None and year == year else "Year N/A"

    vote_avg = movie.get("vote_average")
    rating_str = (
        f"★ {float(vote_avg):.1f}/10"
        if vote_avg is not None and vote_avg == vote_avg and float(vote_avg) > 0
        else "Unrated"
    )
    genres = movie.get("genres_list", []) or []
    badges_html = "".join(
        f'<span class="cm-badge">{html.escape(str(g))}</span>' for g in genres[:2]
    )
    if movie.get("is_external_tmdb"):
        badges_html = '<span class="cm-badge">TMDB API</span>' + badges_html
    if not badges_html:
        badges_html = '<span class="cm-badge">Uncategorized</span>'

    poster_src, _ = get_poster_source(movie, enable_tmdb_lookup=enable_tmdb_lookup)

    sim_html = ""
    reason_html = ""
    if show_similarity and "similarity_score" in movie:
        sim_score = float(movie["similarity_score"])
        sim_html = f'<div class="cm-sim-badge">Cosine {sim_score:.3f}</div>'
        explanation = movie.get("explanation") or {}
        reason_text = str(explanation.get("reason_summary", "") or "")
        if reason_text:
            reason_html = f'<div class="cm-reason">{html.escape(reason_text)}</div>'

    card_html = _compact_html(
        f"""
        <div class="cm-card">
            <div class="cm-poster-wrap">
                <img src="{poster_src}" alt="{html.escape(title)} poster" loading="lazy" />
            </div>
            {sim_html}
            <div class="cm-card-title" title="{html.escape(title)}">{html.escape(title)}</div>
            <div class="cm-card-meta">{html.escape(year_str)} &bull; {html.escape(rating_str)}</div>
            <div class="cm-badge-row">{badges_html}</div>
            {reason_html}
        </div>
        """
    )
    st.markdown(card_html, unsafe_allow_html=True)

    c1, c2 = st.columns(2, gap="small")
    with c1:
        if st.button(
            "Details",
            key=f"{key_prefix}_det_{movie_id}",
            use_container_width=True,
        ):
            on_open_details(movie_id)
            st.rerun()
    with c2:
        if st.button(
            "Similar",
            key=f"{key_prefix}_sim_{movie_id}",
            use_container_width=True,
            type="primary",
        ):
            on_find_similar(movie_id)
            st.rerun()

    wl_label = "Remove saved" if is_saved else "Save title"
    if st.button(
        wl_label,
        key=f"{key_prefix}_wl_{movie_id}",
        use_container_width=True,
        help="Toggle movie in local SQLite watchlist",
    ):
        on_toggle_watchlist(movie)
        st.rerun()


def render_movie_grid(
    movies: list[dict[str, Any]],
    key_prefix: str,
    saved_ids: set[int],
    on_open_details: Callable[[int], None],
    on_find_similar: Callable[[int], None],
    on_toggle_watchlist: Callable[[dict[str, Any]], None],
    enable_tmdb_lookup: bool = True,
    show_similarity: bool = False,
    columns_per_row: int = 4,
) -> None:
    """Render a responsive grid of movie cards with parallel poster prefetch."""
    if not movies:
        return
    prefetch_posters(movies, enable_tmdb_lookup=enable_tmdb_lookup)
    for row_start in range(0, len(movies), columns_per_row):
        row_items = movies[row_start : row_start + columns_per_row]
        cols = st.columns(columns_per_row, gap="medium")
        for col, item in zip(cols, row_items):
            with col:
                mid = int(item["movie_id"])
                render_movie_card(
                    movie=item,
                    key_prefix=f"{key_prefix}_{row_start}",
                    is_saved=mid in saved_ids,
                    on_open_details=on_open_details,
                    on_find_similar=on_find_similar,
                    on_toggle_watchlist=on_toggle_watchlist,
                    enable_tmdb_lookup=enable_tmdb_lookup,
                    show_similarity=show_similarity,
                )
        if row_start + columns_per_row < len(movies):
            st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)


def render_movie_detail_panel(
    movie: dict[str, Any],
    is_saved: bool,
    on_toggle_watchlist: Callable[[dict[str, Any]], None],
    on_find_similar: Callable[[int], None],
    enable_tmdb_lookup: bool = True,
) -> None:
    """Render detailed movie metadata panel without image captions or invented fields."""
    movie_id = int(movie["movie_id"])
    title = str(movie.get("title", "Untitled"))
    orig_title = str(movie.get("original_title", "") or "")
    tagline = str(movie.get("tagline", "") or "")
    overview = str(movie.get("overview", "") or "")
    genres = movie.get("genres_list", []) or []
    keywords = movie.get("keywords_list", []) or []
    cast = movie.get("cast_list", []) or []
    director = str(movie.get("director", "") or "")
    release_date = str(movie.get("release_date", "") or "")
    year = movie.get("release_year")
    year_str = str(int(year)) if year is not None and year == year else "Unavailable"
    rating_str = format_rating(movie.get("vote_average"), movie.get("vote_count"))
    runtime_str = format_runtime(movie.get("runtime"))
    lang_str = language_display_name(movie.get("original_language"))

    poster_src, _ = get_poster_source(movie, enable_tmdb_lookup=enable_tmdb_lookup)

    left_col, right_col = st.columns([1.0, 2.25], gap="large")
    with left_col:
        st.markdown(
            _compact_html(
                f"""
                <div class="cm-poster-wrap" style="max-width:340px;">
                    <img src="{poster_src}" alt="{html.escape(title)} poster" />
                </div>
                """
            ),
            unsafe_allow_html=True,
        )

    with right_col:
        st.markdown(f"## {title}")
        if movie.get("is_external_tmdb"):
            st.caption("Source: Live TMDB API (External title not present in local dataset)")
        if orig_title and orig_title != title:
            st.caption(f"Original title: {orig_title}")
        if tagline:
            st.markdown(f"*\"{tagline}\"*")

        if genres:
            badges_html = "".join(
                f'<span class="cm-badge">{html.escape(g)}</span>' for g in genres
            )
            st.markdown(f'<div class="cm-badge-row">{badges_html}</div>', unsafe_allow_html=True)

        rating_short = rating_str.split(" (")[0]
        st.markdown(
            _compact_html(
                f"""
                <div class="cm-meta-grid">
                    <div class="cm-meta-box">
                        <div class="cm-meta-label">Release Date</div>
                        <div class="cm-meta-value">{html.escape(release_date or year_str)}</div>
                    </div>
                    <div class="cm-meta-box">
                        <div class="cm-meta-label">Rating</div>
                        <div class="cm-meta-value">{html.escape(rating_short)}</div>
                    </div>
                    <div class="cm-meta-box">
                        <div class="cm-meta-label">Runtime</div>
                        <div class="cm-meta-value">{html.escape(runtime_str)}</div>
                    </div>
                    <div class="cm-meta-box">
                        <div class="cm-meta-label">Language</div>
                        <div class="cm-meta-value">{html.escape(lang_str)}</div>
                    </div>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )

        if "votes" in rating_str:
            st.caption(f"Rating source: {rating_str}")

        st.markdown("### Overview")
        if overview:
            st.write(overview)
        else:
            st.info("No plot overview is recorded for this title in the dataset.")

        meta_c1, meta_c2 = st.columns(2)
        with meta_c1:
            st.markdown("**Director**")
            st.write(director if director else "Unavailable in dataset")
        with meta_c2:
            st.markdown("**Top Cast**")
            st.write(", ".join(cast) if cast else "Unavailable in dataset")

        if keywords:
            st.markdown("**Keywords**")
            st.write(", ".join(keywords))

        st.markdown("---")
        act1, act2 = st.columns(2, gap="medium")
        with act1:
            if st.button(
                "Find similar films",
                key=f"detail_find_similar_{movie_id}",
                type="primary",
                use_container_width=True,
            ):
                on_find_similar(movie_id)
                st.rerun()
        with act2:
            wl_text = "Remove from watchlist" if is_saved else "Save to watchlist"
            if st.button(
                wl_text,
                key=f"detail_watchlist_{movie_id}",
                use_container_width=True,
            ):
                on_toggle_watchlist(movie)
                st.rerun()
