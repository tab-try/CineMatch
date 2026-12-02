"""Clean monochrome black, white, and grey design system for CineMatch AI."""

from __future__ import annotations

import streamlit as st


def inject_custom_css() -> None:
    """Inject crisp, clutter-free monochrome CSS with subtle motion."""
    st.markdown(
        """
        <style>
        :root {
            --cm-bg: #050505;
            --cm-surface: #0E0E10;
            --cm-surface-2: #16161A;
            --cm-border: rgba(255, 255, 255, 0.10);
            --cm-border-strong: rgba(255, 255, 255, 0.34);
            --cm-text: #F5F5F5;
            --cm-muted: #A1A1AA;
            --cm-subtle: #71717A;
            --cm-white: #FFFFFF;
        }

        @keyframes cmHeroEnter {
            from {
                opacity: 0;
                transform: translateY(8px);
            }
            to {
                opacity: 1;
                transform: translateY(0);
            }
        }

        @keyframes cmLanePulse {
            0%, 100% {
                opacity: 0.35;
                transform: scale(0.92);
            }
            50% {
                opacity: 1;
                transform: scale(1.12);
            }
        }

        .stApp {
            background: #050505;
            color: var(--cm-text);
        }

        section[data-testid="stSidebar"] {
            background-color: #0A0A0C;
            border-right: 1px solid rgba(255, 255, 255, 0.08);
        }

        .block-container {
            padding-top: 1.2rem;
            padding-bottom: 2.5rem;
            padding-left: 1.5rem;
            padding-right: 1.5rem;
            max-width: 1180px;
        }

        /* Minimal Header Bar */
        .cm-topbar {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 0.75rem;
            padding: 0.5rem 0 0.9rem 0;
            margin-bottom: 0.75rem;
            border-bottom: 1px solid var(--cm-border);
        }

        .cm-brand-title {
            font-size: 1.4rem;
            font-weight: 800;
            letter-spacing: -0.03em;
            color: #FFFFFF;
            margin: 0;
            line-height: 1.1;
        }

        .cm-brand-tagline {
            font-size: 0.82rem;
            color: var(--cm-muted);
            margin: 0.15rem 0 0 0;
        }

        .cm-pill-group {
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem;
            align-items: center;
        }

        .cm-status-pill {
            display: inline-flex;
            align-items: center;
            padding: 0.24rem 0.68rem;
            border-radius: 999px;
            font-size: 0.73rem;
            font-weight: 600;
            border: 1px solid rgba(255, 255, 255, 0.18);
            background: #0E0E10;
            color: #D4D4D8;
            white-space: nowrap;
        }

        .cm-status-pill.full {
            border-color: rgba(255, 255, 255, 0.3);
            color: #FFFFFF;
        }

        .cm-status-pill.demo {
            border-style: dashed;
        }

        /* Editorial Hero Showcase */
        .cm-hero {
            animation: cmHeroEnter 0.4s ease-out both;
            background: linear-gradient(145deg, #111114 0%, #08080A 100%);
            border: 1px solid rgba(255, 255, 255, 0.12);
            border-radius: 16px;
            padding: 1.6rem 1.75rem;
            margin-bottom: 0.9rem;
        }

        .cm-hero-fact {
            font-size: 0.75rem;
            font-weight: 600;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            color: #A1A1AA;
            margin-bottom: 0.55rem;
        }

        .cm-hero-title {
            font-size: 2.1rem;
            font-weight: 800;
            letter-spacing: -0.03em;
            color: #FFFFFF;
            margin: 0 0 0.4rem 0;
            line-height: 1.12;
        }

        .cm-hero-meta {
            color: #D4D4D8;
            font-size: 0.86rem;
            font-weight: 500;
        }

        .cm-hero-overview {
            font-size: 0.94rem;
            line-height: 1.6;
            color: #A1A1AA;
            margin: 0.75rem 0 0 0;
        }

        /* Clean Borderless Poster-First Cards */
        .cm-card {
            padding: 0 0 0.35rem 0;
            transition: transform 0.18s ease;
        }

        .cm-card:hover {
            transform: translateY(-2px);
        }

        .cm-poster-wrap {
            width: 100%;
            aspect-ratio: 2 / 3;
            border-radius: 10px;
            overflow: hidden;
            background: #111114;
            border: 1px solid rgba(255, 255, 255, 0.10);
            margin-bottom: 0.55rem;
            transition: border-color 0.18s ease, box-shadow 0.18s ease;
        }

        .cm-card:hover .cm-poster-wrap {
            border-color: rgba(255, 255, 255, 0.36);
            box-shadow: 0 12px 26px rgba(0, 0, 0, 0.75);
        }

        .cm-poster-wrap img {
            width: 100%;
            height: 100%;
            object-fit: cover;
            display: block;
            transition: transform 0.25s ease;
        }

        .cm-card:hover .cm-poster-wrap img {
            transform: scale(1.025);
        }

        .cm-card-title {
            font-size: 0.94rem;
            font-weight: 700;
            color: #FFFFFF;
            margin: 0 0 0.18rem 0;
            line-height: 1.3;
            display: -webkit-box;
            -webkit-line-clamp: 2;
            -webkit-box-orient: vertical;
            overflow: hidden;
            min-height: 2.5em;
        }

        .cm-card-meta {
            font-size: 0.79rem;
            color: #A1A1AA;
            margin-bottom: 0.35rem;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }

        .cm-badge-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.28rem;
            margin-bottom: 0.25rem;
        }

        .cm-badge {
            display: inline-block;
            font-size: 0.69rem;
            font-weight: 600;
            padding: 0.14rem 0.48rem;
            border-radius: 999px;
            background: #111114;
            border: 1px solid rgba(255, 255, 255, 0.14);
            color: #D4D4D8;
            white-space: nowrap;
        }

        .cm-sim-badge {
            display: inline-block;
            font-size: 0.71rem;
            font-weight: 700;
            padding: 0.16rem 0.54rem;
            border-radius: 999px;
            background: #FFFFFF;
            color: #050505;
            margin-bottom: 0.35rem;
            white-space: nowrap;
        }

        .cm-reason {
            font-size: 0.77rem;
            color: #A1A1AA;
            line-height: 1.4;
            min-height: 2.3em;
            margin-top: 0.2rem;
        }

        /* Stat Cards & Detail Metadata Grid */
        .cm-stat-card {
            background: #0E0E10;
            border: 1px solid var(--cm-border);
            border-radius: 12px;
            padding: 0.85rem 1rem;
        }

        .cm-stat-label {
            font-size: 0.71rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #71717A;
            margin-bottom: 0.2rem;
            font-weight: 600;
        }

        .cm-stat-value {
            font-size: 1.4rem;
            font-weight: 800;
            color: #FFFFFF;
            letter-spacing: -0.02em;
        }

        .cm-meta-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(130px, 1fr));
            gap: 0.65rem;
            margin: 0.9rem 0 1.05rem 0;
        }

        .cm-meta-box {
            background: #0E0E10;
            border: 1px solid var(--cm-border);
            border-radius: 12px;
            padding: 0.7rem 0.85rem;
        }

        .cm-meta-label {
            font-size: 0.7rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #71717A;
            margin-bottom: 0.18rem;
            font-weight: 600;
        }

        .cm-meta-value {
            font-size: 1rem;
            font-weight: 700;
            color: #FFFFFF;
            word-break: break-word;
        }

        /* Software Architecture Diagram Card */
        .cm-diagram-card {
            background: #0E0E10;
            border: 1px solid var(--cm-border);
            border-radius: 14px;
            padding: 1.2rem;
            margin: 0.8rem 0 1.2rem 0;
        }

        .cm-diagram-grid {
            display: grid;
            grid-template-columns: 1fr auto 1.15fr auto 1.35fr auto 1fr;
            align-items: center;
            gap: 0.55rem;
        }

        .cm-diag-node {
            background: #141417;
            border: 1px solid rgba(255, 255, 255, 0.16);
            border-radius: 10px;
            padding: 0.72rem 0.85rem;
        }

        .cm-diag-node.core {
            border-color: rgba(255, 255, 255, 0.4);
            background: #18181C;
        }

        .cm-diag-title {
            font-size: 0.82rem;
            font-weight: 700;
            color: #FFFFFF;
            margin-bottom: 0.16rem;
        }

        .cm-diag-sub {
            font-size: 0.73rem;
            color: #A1A1AA;
            line-height: 1.35;
        }

        .cm-diag-lanes {
            display: flex;
            flex-direction: column;
            gap: 0.38rem;
        }

        .cm-diag-lane {
            display: flex;
            align-items: center;
            gap: 0.45rem;
            background: #141417;
            border: 1px solid rgba(255, 255, 255, 0.14);
            border-radius: 8px;
            padding: 0.4rem 0.62rem;
            font-size: 0.74rem;
            color: #E4E4E7;
        }

        .cm-diag-dot {
            width: 7px;
            height: 7px;
            border-radius: 50%;
            background: #FFFFFF;
            flex-shrink: 0;
            animation: cmLanePulse 2.8s ease-in-out infinite;
        }

        .cm-diag-lane:nth-child(2) .cm-diag-dot {
            animation-delay: 0.6s;
        }

        .cm-diag-lane:nth-child(3) .cm-diag-dot {
            animation-delay: 1.2s;
        }

        .cm-diag-arrow {
            color: #71717A;
            font-size: 1rem;
            font-weight: 700;
            text-align: center;
        }

        /* Section Headings */
        .cm-section-title {
            font-size: 1.22rem;
            font-weight: 700;
            letter-spacing: -0.015em;
            color: #FFFFFF;
            margin: 1.6rem 0 0.18rem 0;
        }

        .cm-section-sub {
            font-size: 0.85rem;
            color: #A1A1AA;
            margin: 0 0 0.85rem 0;
        }

        /* Single-line Footer */
        .cm-footer {
            margin-top: 2.75rem;
            padding-top: 1rem;
            border-top: 1px solid rgba(255, 255, 255, 0.1);
            font-size: 0.77rem;
            color: #71717A;
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            gap: 0.5rem;
        }

        /* Monochrome Button Pair */
        div.stButton > button,
        div.stFormSubmitButton > button {
            min-height: 44px;
            border-radius: 9px;
            font-size: 0.86rem;
            transition: transform 0.14s ease, background-color 0.14s ease, border-color 0.14s ease;
        }

        div.stButton > button[kind="primary"],
        div.stFormSubmitButton > button[kind="primary"] {
            background: #FFFFFF;
            border: 1px solid #FFFFFF;
            color: #050505;
            font-weight: 700;
        }

        div.stButton > button[kind="primary"]:hover,
        div.stFormSubmitButton > button[kind="primary"]:hover {
            background: #E4E4E7;
            border-color: #E4E4E7;
            color: #050505;
            transform: translateY(-1px);
        }

        div.stButton > button[kind="secondary"],
        div.stFormSubmitButton > button[kind="secondary"] {
            background: #0E0E10;
            border: 1px solid rgba(255, 255, 255, 0.18);
            color: #F4F4F5;
            font-weight: 600;
        }

        div.stButton > button[kind="secondary"]:hover,
        div.stFormSubmitButton > button[kind="secondary"]:hover {
            background: #1A1A1E;
            border-color: rgba(255, 255, 255, 0.42);
            color: #FFFFFF;
            transform: translateY(-1px);
        }

        div.stButton > button:active,
        div.stFormSubmitButton > button:active {
            transform: translateY(1px) scale(0.99);
        }

        div.stButton > button:focus-visible,
        div.stFormSubmitButton > button:focus-visible {
            outline: 2px solid #FFFFFF;
            outline-offset: 2px;
        }

        div.stButton > button:disabled {
            opacity: 0.4;
            transform: none;
        }

        div[data-baseweb="input"] > div,
        div[data-baseweb="select"] > div {
            background-color: #0E0E10 !important;
            border-color: rgba(255, 255, 255, 0.16) !important;
            color: #F5F5F5 !important;
            border-radius: 9px !important;
        }

        @media (max-width: 900px) {
            .cm-diagram-grid {
                grid-template-columns: 1fr;
            }
            .cm-diag-arrow {
                transform: rotate(90deg);
            }
        }

        @media (max-width: 768px) {
            .cm-hero-title {
                font-size: 1.5rem;
            }
            .cm-brand-title {
                font-size: 1.25rem;
            }
        }

        @media (prefers-reduced-motion: reduce) {
            .cm-hero,
            .cm-diag-dot,
            .cm-card,
            .cm-poster-wrap img,
            div.stButton > button,
            div.stFormSubmitButton > button {
                animation: none !important;
                transition: none !important;
                transform: none !important;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
