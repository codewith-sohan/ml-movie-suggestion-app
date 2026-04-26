"""
recommender/train.py
─────────────────────
Reads raw CSVs → runs the cleaning pipeline → vectorises → computes cosine
similarity → writes artifacts/movies.pkl and artifacts/similarity.pkl.

Usage (from project root)
--------------------------
    python -m recommender.train                        # default paths
    python -m recommender.train --movies data/raw/tmdb_5000_movies.csv \\
                                 --credits data/raw/tmdb_5000_credits.csv \\
                                 --out artifacts/
"""

from __future__ import annotations

import argparse
import logging
import pickle
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from recommender.preprocessing import clean, load_and_merge

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Defaults
# ─────────────────────────────────────────────────────────────────────────────
DEFAULT_MOVIES_PATH  = "data/raw/tmdb_5000_movies.csv"
DEFAULT_CREDITS_PATH = "data/raw/tmdb_5000_credits.csv"
DEFAULT_ARTIFACTS    = "artifacts"

MAX_FEATURES = 5_000


# ─────────────────────────────────────────────────────────────────────────────
# Core training function (importable for tests)
# ─────────────────────────────────────────────────────────────────────────────

def build_artifacts(
    movies_path: str  = DEFAULT_MOVIES_PATH,
    credits_path: str = DEFAULT_CREDITS_PATH,
    out_dir: str      = DEFAULT_ARTIFACTS,
) -> tuple[object, np.ndarray]:
    """
    End-to-end pipeline.

    Returns
    -------
    movies_df : pd.DataFrame
        Cleaned frame with columns ``movie_id`` and ``title`` (no tags).
    similarity : np.ndarray  shape (n, n)
        Pairwise cosine-similarity matrix aligned to ``movies_df`` row order.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # ── Load & clean ──────────────────────────────────────────────────────────
    t0 = perf_counter()
    logger.info("Loading and merging CSVs …")
    raw = load_and_merge(movies_path, credits_path)

    logger.info("Cleaning data …")
    df = clean(raw)
    logger.info("  Clean shape: %s", df.shape)

    # ── Vectorise ─────────────────────────────────────────────────────────────
    logger.info("Vectorising tags with CountVectorizer(max_features=%d) …", MAX_FEATURES)
    cv = CountVectorizer(max_features=MAX_FEATURES, stop_words="english")
    vectors = cv.fit_transform(df["tags"]).toarray()
    logger.info("  Vectors shape: %s", vectors.shape)

    # ── Cosine similarity ─────────────────────────────────────────────────────
    logger.info("Computing cosine similarity …  (may take ~30 s and ~1 GB RAM)")
    similarity: np.ndarray = cosine_similarity(vectors)
    logger.info("  Similarity shape: %s  |  elapsed: %.1f s",
                similarity.shape, perf_counter() - t0)

    # ── Export ────────────────────────────────────────────────────────────────
    movies_export = df[["movie_id", "title"]].copy()

    movies_pkl     = out / "movies.pkl"
    similarity_pkl = out / "similarity.pkl"

    with open(movies_pkl, "wb") as f:
        pickle.dump(movies_export, f)
    with open(similarity_pkl, "wb") as f:
        pickle.dump(similarity, f)

    logger.info("Saved  →  %s  (%d rows)", movies_pkl, len(movies_export))
    logger.info("Saved  →  %s  %s", similarity_pkl, similarity.shape)
    logger.info("Total time: %.1f s", perf_counter() - t0)

    return movies_export, similarity


# ─────────────────────────────────────────────────────────────────────────────
# CLI entry-point
# ─────────────────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build CineMatch recommender artifacts.")
    p.add_argument("--movies",  default=DEFAULT_MOVIES_PATH,  help="Path to tmdb_5000_movies.csv")
    p.add_argument("--credits", default=DEFAULT_CREDITS_PATH, help="Path to tmdb_5000_credits.csv")
    p.add_argument("--out",     default=DEFAULT_ARTIFACTS,    help="Output directory for .pkl files")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    build_artifacts(args.movies, args.credits, args.out)
