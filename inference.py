"""
recommender/inference.py
─────────────────────────
Pure inference helpers.

Public API
----------
recommend(title, movies_df, similarity) -> list[dict]
fetch_poster(movie_id, api_key)          -> str | None
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
import requests

logger = logging.getLogger(__name__)

TMDB_IMAGE_BASE = "https://image.tmdb.org/t/p/w500"
TMDB_MOVIE_URL  = "https://api.themoviedb.org/3/movie/{movie_id}?api_key={api_key}"
_REQUEST_TIMEOUT = 5   # seconds


# ─────────────────────────────────────────────────────────────────────────────
# Poster fetching
# ─────────────────────────────────────────────────────────────────────────────

def fetch_poster(movie_id: int | str, api_key: str | None) -> str | None:
    """
    Return the full poster URL for *movie_id* or ``None`` on any failure.

    Never raises — the app keeps working without posters.
    """
    if not api_key:
        return None
    try:
        url  = TMDB_MOVIE_URL.format(movie_id=movie_id, api_key=api_key)
        resp = requests.get(url, timeout=_REQUEST_TIMEOUT)
        resp.raise_for_status()
        path = resp.json().get("poster_path")
        if path:
            return TMDB_IMAGE_BASE + path
    except Exception as exc:            # noqa: BLE001
        logger.debug("Poster fetch failed for movie_id=%s: %s", movie_id, exc)
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Recommendation logic
# ─────────────────────────────────────────────────────────────────────────────

def recommend(
    title: str,
    movies_df: pd.DataFrame,
    similarity: np.ndarray,
    n: int = 5,
    api_key: str | None = None,
) -> list[dict[str, Any]]:
    """
    Return the top *n* movies most similar to *title*.

    Parameters
    ----------
    title      : exact title string as stored in ``movies_df["title"]``
    movies_df  : DataFrame with at least ``movie_id`` and ``title`` columns
    similarity : square numpy array aligned to ``movies_df`` row order
    n          : number of recommendations
    api_key    : TMDB API key; ``None`` ↔ no poster fetching

    Returns
    -------
    list of dicts with keys: ``title``, ``movie_id``, ``poster_url``

    Raises
    ------
    ValueError  if *title* is not found in ``movies_df``
    """
    matches = movies_df.index[movies_df["title"] == title].tolist()
    if not matches:
        raise ValueError(f"Movie '{title}' not found in the dataset.")

    idx    = matches[0]
    scores = list(enumerate(similarity[idx]))
    scores.sort(key=lambda x: x[1], reverse=True)

    # Skip index 0 which is the query movie itself; guard duplicates
    seen: set[str] = {title}
    results: list[dict] = []

    for i, _score in scores[1:]:
        row = movies_df.iloc[i]
        t   = row["title"]
        if t in seen:
            continue
        seen.add(t)
        results.append({
            "title":      t,
            "movie_id":   int(row["movie_id"]),
            "poster_url": fetch_poster(row["movie_id"], api_key),
        })
        if len(results) == n:
            break

    return results
