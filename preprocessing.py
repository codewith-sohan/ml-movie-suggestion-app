"""
recommender/preprocessing.py
─────────────────────────────
Pure-function helpers for cleaning the TMDB 5000 dataset.
Every function is side-effect-free and independently testable.
"""

from __future__ import annotations

import ast
import logging
from typing import Any

import pandas as pd
from nltk.stem import PorterStemmer

logger = logging.getLogger(__name__)
_stemmer = PorterStemmer()


# ─────────────────────────────────────────────────────────────────────────────
# JSON-like string parsers
# ─────────────────────────────────────────────────────────────────────────────

def parse_name_list(raw: Any) -> list[str]:
    """
    Parse a JSON-like string of ``[{"name": …}, …]`` into a list of names.

    Returns an empty list for any falsy or unparseable input so downstream
    code never crashes on missing data.

    Examples
    --------
    >>> parse_name_list('[{"name": "Action"}, {"name": "Drama"}]')
    ['Action', 'Drama']
    >>> parse_name_list(float('nan'))
    []
    """
    if not raw or (isinstance(raw, float)):   # catches NaN
        return []
    try:
        records = ast.literal_eval(raw)
        if not isinstance(records, list):
            return []
        return [r["name"] for r in records if isinstance(r, dict) and "name" in r]
    except (ValueError, SyntaxError):
        logger.warning("Could not parse: %r", raw)
        return []


def parse_top_cast(raw: Any, n: int = 3) -> list[str]:
    """
    Return the first *n* actor names from a TMDB cast JSON string.

    Examples
    --------
    >>> raw = '[{"name": "A"}, {"name": "B"}, {"name": "C"}, {"name": "D"}]'
    >>> parse_top_cast(raw, n=3)
    ['A', 'B', 'C']
    """
    return parse_name_list(raw)[:n]


def parse_director(raw: Any) -> list[str]:
    """
    Return ``[director_name]`` from a TMDB crew JSON string, or ``[]``.

    Examples
    --------
    >>> raw = '[{"name": "P. T. Anderson", "job": "Director"}]'
    >>> parse_director(raw)
    ['P. T. Anderson']
    >>> parse_director('[{"name": "John Doe", "job": "Producer"}]')
    []
    """
    if not raw or isinstance(raw, float):
        return []
    try:
        records = ast.literal_eval(raw)
        for r in records:
            if isinstance(r, dict) and r.get("job") == "Director":
                return [r["name"]]
    except (ValueError, SyntaxError):
        logger.warning("Could not parse crew: %r", raw)
    return []


# ─────────────────────────────────────────────────────────────────────────────
# Token helpers
# ─────────────────────────────────────────────────────────────────────────────

def collapse_spaces(tokens: list[str]) -> list[str]:
    """
    Remove internal spaces so multi-word names stay as one token.

    Examples
    --------
    >>> collapse_spaces(["Sam Raimi", "Science Fiction"])
    ['SamRaimi', 'ScienceFiction']
    """
    return [t.replace(" ", "") for t in tokens]


def stem_text(text: str) -> str:
    """
    Lowercase, split, stem every word, and rejoin.

    Examples
    --------
    >>> stem_text("loving loved")  # doctest: +SKIP
    'love love'
    """
    return " ".join(_stemmer.stem(w) for w in text.lower().split())


def build_tags(row: pd.Series) -> str:
    """
    Concatenate all feature tokens into one lowercase tags string.

    ``overview`` is already a list[str] at this point (split words).
    ``genres``, ``keywords``, ``cast``, ``director`` are list[str] with
    spaces already collapsed.

    Returns an empty string for rows where every field is empty.
    """
    tokens: list[str] = (
        list(row.get("overview", []))
        + list(row.get("genres", []))
        + list(row.get("keywords", []))
        + list(row.get("cast", []))
        + list(row.get("director", []))
    )
    return " ".join(tokens).lower()


# ─────────────────────────────────────────────────────────────────────────────
# Full pipeline
# ─────────────────────────────────────────────────────────────────────────────

def load_and_merge(movies_path: str, credits_path: str) -> pd.DataFrame:
    """
    Read both CSVs, merge on ``title``, and return the raw combined frame.
    """
    movies  = pd.read_csv(movies_path)
    credits = pd.read_csv(credits_path)

    # Credits CSV may use 'movie_id' instead of 'id'
    if "movie_id" in credits.columns and "id" not in credits.columns:
        credits = credits.rename(columns={"movie_id": "id"})

    merged = movies.merge(credits, on="title", suffixes=("", "_credits"))
    logger.info("Merged shape: %s", merged.shape)
    return merged


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply the full cleaning pipeline and return a frame with columns:
    ``movie_id``, ``title``, ``tags``.

    Steps
    -----
    1. Rename ``id`` → ``movie_id``.
    2. Keep only relevant columns.
    3. Drop rows missing ``movie_id`` or ``title``; drop duplicate titles.
    4. Fill missing text with safe defaults.
    5. Parse JSON-like string columns.
    6. Collapse spaces in name tokens.
    7. Build and stem the final ``tags`` string.
    """
    # ── 1. Rename ────────────────────────────────────────────────────────────
    df = df.rename(columns={"id": "movie_id"})

    # ── 2. Select columns ────────────────────────────────────────────────────
    cols = ["movie_id", "title", "overview", "genres", "keywords", "cast", "crew"]
    df = df[[c for c in cols if c in df.columns]].copy()

    # ── 3. Drop bad rows ─────────────────────────────────────────────────────
    df = df.dropna(subset=["movie_id", "title"])
    df = df.drop_duplicates(subset=["title"])

    # ── 4. Fill missing values ───────────────────────────────────────────────
    df["overview"]  = df["overview"].fillna("")
    for col in ["genres", "keywords", "cast", "crew"]:
        if col in df.columns:
            df[col] = df[col].fillna("[]")

    # ── 5. Parse ─────────────────────────────────────────────────────────────
    df["genres"]   = df["genres"].apply(parse_name_list)
    df["keywords"] = df["keywords"].apply(parse_name_list)
    df["cast"]     = df["cast"].apply(parse_top_cast)
    df["director"] = df.get("crew", pd.Series(["[]"] * len(df))).apply(parse_director)
    df["overview"] = df["overview"].apply(lambda t: t.split() if isinstance(t, str) else [])

    # ── 6. Collapse multi-word names ─────────────────────────────────────────
    for col in ["genres", "keywords", "cast", "director"]:
        df[col] = df[col].apply(collapse_spaces)

    # ── 7. Tags ──────────────────────────────────────────────────────────────
    df["tags"] = df.apply(build_tags, axis=1).apply(stem_text)

    return df[["movie_id", "title", "tags"]].reset_index(drop=True)
