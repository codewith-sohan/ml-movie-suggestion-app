"""
app.py  –  CineMatch · Content-Based Movie Recommender
────────────────────────────────────────────────────────
Run:   streamlit run app.py

Artifacts expected:
    artifacts/movies.pkl
    artifacts/similarity.pkl

Optional TMDB_API_KEY via .streamlit/secrets.toml or environment variable.
"""

from __future__ import annotations

import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

# ─────────────────────────────────────────────────────────────────────────────
# Page config  (must be first Streamlit call)
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="CineMatch",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ─────────────────────────────────────────────────────────────────────────────
# Global CSS — dark cinematic theme
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bebas+Neue&family=Inter:wght@300;400;500&display=swap');

/* ── Root palette ── */
:root {
    --bg:        #0d0d0d;
    --surface:   #161616;
    --border:    #2a2a2a;
    --gold:      #f5c518;
    --gold-dim:  #c9a214;
    --text:      #e8e8e8;
    --muted:     #666;
    --radius:    10px;
}

/* ── Base ── */
html, body, [data-testid="stAppViewContainer"] {
    background: var(--bg) !important;
    color: var(--text);
    font-family: 'Inter', sans-serif;
}
[data-testid="stHeader"], footer { display: none !important; }
[data-testid="stMainBlockContainer"] { padding: 0 2rem 4rem !important; max-width: 1100px; margin: auto; }
section[data-testid="stMain"] { background: var(--bg) !important; }

/* ── Hero ── */
.hero {
    text-align: center;
    padding: 3.5rem 0 2rem;
}
.hero-logo {
    font-family: 'Bebas Neue', sans-serif;
    font-size: clamp(3.5rem, 8vw, 6.5rem);
    letter-spacing: .06em;
    line-height: 1;
    color: var(--gold);
    margin: 0;
    text-shadow: 0 0 60px rgba(245,197,24,.25);
}
.hero-tagline {
    font-size: .9rem;
    font-weight: 300;
    color: var(--muted);
    letter-spacing: .25em;
    text-transform: uppercase;
    margin-top: .4rem;
}

/* ── Search area ── */
.search-label {
    font-size: .75rem;
    font-weight: 500;
    letter-spacing: .18em;
    text-transform: uppercase;
    color: var(--muted);
    margin-bottom: .4rem;
}
div[data-baseweb="select"] {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius) !important;
}
div[data-baseweb="select"]:focus-within {
    border-color: var(--gold) !important;
    box-shadow: 0 0 0 2px rgba(245,197,24,.15) !important;
}
div[data-baseweb="select"] * { color: var(--text) !important; }
div[data-baseweb="popover"] { background: var(--surface) !important; border: 1px solid var(--border) !important; }

/* ── Recommend button ── */
div.stButton > button {
    width: 100%;
    background: var(--gold) !important;
    color: #000 !important;
    font-family: 'Bebas Neue', sans-serif;
    font-size: 1.15rem;
    letter-spacing: .1em;
    border: none !important;
    border-radius: var(--radius) !important;
    padding: .65rem 0 !important;
    margin-top: .25rem;
    transition: background .2s, transform .1s;
}
div.stButton > button:hover {
    background: var(--gold-dim) !important;
    transform: translateY(-1px);
}
div.stButton > button:active { transform: translateY(0); }

/* ── Section header ── */
.section-title {
    font-family: 'Bebas Neue', sans-serif;
    font-size: 1.4rem;
    letter-spacing: .12em;
    color: var(--text);
    border-left: 3px solid var(--gold);
    padding-left: .6rem;
    margin: 2.5rem 0 1.2rem;
}

/* ── Movie cards ── */
.card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    overflow: hidden;
    transition: transform .2s, border-color .2s, box-shadow .2s;
    height: 100%;
}
.card:hover {
    transform: translateY(-4px);
    border-color: var(--gold);
    box-shadow: 0 8px 32px rgba(245,197,24,.12);
}
.card img {
    width: 100%;
    aspect-ratio: 2/3;
    object-fit: cover;
    display: block;
}
.card-placeholder {
    width: 100%;
    aspect-ratio: 2/3;
    background: linear-gradient(160deg, #1a1a1a 0%, #222 100%);
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    gap: .5rem;
    color: var(--muted);
    font-size: .75rem;
    letter-spacing: .12em;
    text-transform: uppercase;
}
.card-placeholder span { font-size: 2.5rem; }
.card-body {
    padding: .75rem .8rem .9rem;
}
.card-title {
    font-size: .9rem;
    font-weight: 500;
    line-height: 1.35;
    color: var(--text);
    margin: 0;
}
.card-rank {
    font-family: 'Bebas Neue', sans-serif;
    font-size: .75rem;
    letter-spacing: .12em;
    color: var(--gold);
    margin-bottom: .2rem;
}

/* ── No-key notice ── */
.key-notice {
    background: #1c1700;
    border: 1px solid #3d3000;
    border-radius: 8px;
    padding: .6rem 1rem;
    font-size: .8rem;
    color: #a88f30;
    margin-bottom: 1rem;
}

/* ── Spinner text ── */
.stSpinner > div { border-top-color: var(--gold) !important; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Load artifacts  (cached — runs once per session)
# ─────────────────────────────────────────────────────────────────────────────

ARTIFACTS = Path("artifacts")


@st.cache_resource(show_spinner="Loading model …")
def load_artifacts():
    movies_path = ARTIFACTS / "movies.pkl"
    sim_path    = ARTIFACTS / "similarity.pkl"

    if not movies_path.exists() or not sim_path.exists():
        return None, None

    with open(movies_path, "rb") as f:
        movies_df: pd.DataFrame = pickle.load(f)
    with open(sim_path, "rb") as f:
        similarity: np.ndarray = pickle.load(f)

    return movies_df.reset_index(drop=True), similarity


# ─────────────────────────────────────────────────────────────────────────────
# TMDB API key  (env var takes precedence over st.secrets)
# ─────────────────────────────────────────────────────────────────────────────

def get_api_key() -> str | None:
    key = os.environ.get("TMDB_API_KEY")
    if not key:
        try:
            key = st.secrets.get("TMDB_API_KEY")
        except Exception:  # noqa: BLE001
            pass
    return key or None


# ─────────────────────────────────────────────────────────────────────────────
# Poster fetching  (cached per movie_id)
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_data(ttl=3600, show_spinner=False)
def _cached_poster(movie_id: int, api_key: str) -> str | None:
    from recommender.inference import fetch_poster
    return fetch_poster(movie_id, api_key)


def get_poster(movie_id: int, api_key: str | None) -> str | None:
    if not api_key:
        return None
    return _cached_poster(movie_id, api_key)


# ─────────────────────────────────────────────────────────────────────────────
# Movie card HTML
# ─────────────────────────────────────────────────────────────────────────────

def movie_card(rank: int, title: str, poster_url: str | None) -> str:
    img_html = (
        f'<img src="{poster_url}" alt="{title}" loading="lazy">'
        if poster_url else
        '<div class="card-placeholder"><span>🎬</span>No poster</div>'
    )
    return f"""
    <div class="card">
        {img_html}
        <div class="card-body">
            <div class="card-rank">#{rank}</div>
            <p class="card-title">{title}</p>
        </div>
    </div>
    """


# ─────────────────────────────────────────────────────────────────────────────
# App layout
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    movies_df, similarity = load_artifacts()

    # ── Hero ──────────────────────────────────────────────────────────────────
    st.markdown("""
    <div class="hero">
        <h1 class="hero-logo">CineMatch</h1>
        <p class="hero-tagline">Content-based movie recommendations</p>
    </div>
    """, unsafe_allow_html=True)

    # ── Artifacts missing ─────────────────────────────────────────────────────
    if movies_df is None:
        st.error(
            "**Artifacts not found.**  Run the training script first:\n\n"
            "```\npython -m recommender.train\n```"
        )
        return

    api_key = get_api_key()

    # ── No-key notice ─────────────────────────────────────────────────────────
    if not api_key:
        st.markdown(
            '<div class="key-notice">🔑 '
            '<strong>TMDB_API_KEY not set</strong> — posters are hidden. '
            'Add the key to <code>.streamlit/secrets.toml</code> to enable them.'
            '</div>',
            unsafe_allow_html=True,
        )

    # ── Search UI ─────────────────────────────────────────────────────────────
    titles = movies_df["title"].sort_values().tolist()

    col_sel, col_btn = st.columns([4, 1], gap="small")

    with col_sel:
        st.markdown('<p class="search-label">Choose a movie</p>', unsafe_allow_html=True)
        selected = st.selectbox(
            "Choose a movie",
            options=titles,
            index=titles.index("The Dark Knight") if "The Dark Knight" in titles else 0,
            label_visibility="collapsed",
        )

    with col_btn:
        st.markdown('<p class="search-label">&nbsp;</p>', unsafe_allow_html=True)
        find = st.button("Find matches", use_container_width=True)

    # ── Recommendations ───────────────────────────────────────────────────────
    if find or selected:
        from recommender.inference import recommend

        with st.spinner("Finding matches …"):
            try:
                results = recommend(selected, movies_df, similarity, n=5, api_key=api_key)
            except ValueError as exc:
                st.error(str(exc))
                return

        st.markdown(
            f'<div class="section-title">Because you liked &nbsp;{selected}</div>',
            unsafe_allow_html=True,
        )

        cols = st.columns(5, gap="medium")
        for rank, (col, rec) in enumerate(zip(cols, results), start=1):
            with col:
                st.markdown(
                    movie_card(rank, rec["title"], rec["poster_url"]),
                    unsafe_allow_html=True,
                )


if __name__ == "__main__":
    main()
