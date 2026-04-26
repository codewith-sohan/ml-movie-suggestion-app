"""
tests/test_recommender.py
──────────────────────────
Run:  pytest -q
"""

from __future__ import annotations

import json
import numpy as np
import pandas as pd
import pytest

# ─────────────────────────────────────────────────────────────────────────────
# preprocessing helpers
# ─────────────────────────────────────────────────────────────────────────────

from recommender.preprocessing import (
    build_tags,
    collapse_spaces,
    parse_director,
    parse_name_list,
    parse_top_cast,
    stem_text,
)


class TestParseNameList:
    def test_valid_genres(self):
        raw = json.dumps([{"id": 28, "name": "Action"}, {"id": 18, "name": "Drama"}])
        assert parse_name_list(raw) == ["Action", "Drama"]

    def test_valid_keywords(self):
        raw = json.dumps([{"id": 1, "name": "based on novel"}])
        assert parse_name_list(raw) == ["based on novel"]

    def test_empty_list(self):
        assert parse_name_list("[]") == []

    def test_nan(self):
        assert parse_name_list(float("nan")) == []

    def test_none(self):
        assert parse_name_list(None) == []

    def test_malformed_string(self):
        assert parse_name_list("not a list") == []


class TestParseTopCast:
    def _crew(self, names):
        return json.dumps([{"name": n} for n in names])

    def test_returns_top_three_by_default(self):
        raw = self._crew(["Alice", "Bob", "Carol", "Dave"])
        assert parse_top_cast(raw) == ["Alice", "Bob", "Carol"]

    def test_respects_n_param(self):
        raw = self._crew(["Alice", "Bob", "Carol", "Dave"])
        assert parse_top_cast(raw, n=2) == ["Alice", "Bob"]

    def test_fewer_than_n(self):
        raw = self._crew(["Alice"])
        assert parse_top_cast(raw, n=3) == ["Alice"]

    def test_empty_cast(self):
        assert parse_top_cast("[]") == []


class TestParseDirector:
    def _crew(self, entries):
        return json.dumps(entries)

    def test_finds_director(self):
        raw = self._crew([
            {"name": "Joe Editor",   "job": "Editor"},
            {"name": "Jane Director","job": "Director"},
        ])
        assert parse_director(raw) == ["Jane Director"]

    def test_no_director(self):
        raw = self._crew([{"name": "Joe", "job": "Producer"}])
        assert parse_director(raw) == []

    def test_empty_crew(self):
        assert parse_director("[]") == []

    def test_nan(self):
        assert parse_director(float("nan")) == []


class TestCollapseSpaces:
    def test_multi_word(self):
        assert collapse_spaces(["Sam Raimi", "Science Fiction"]) == [
            "SamRaimi", "ScienceFiction"
        ]

    def test_single_word_unchanged(self):
        assert collapse_spaces(["Action", "Drama"]) == ["Action", "Drama"]

    def test_empty_list(self):
        assert collapse_spaces([]) == []


class TestBuildTags:
    def _row(self, **kwargs):
        defaults = dict(overview=[], genres=[], keywords=[], cast=[], director=[])
        defaults.update(kwargs)
        return pd.Series(defaults)

    def test_joins_all_fields(self):
        row = self._row(
            overview=["great", "film"],
            genres=["Action"],
            keywords=["hero"],
            cast=["AliceName"],
            director=["JaneDirector"],
        )
        result = build_tags(row)
        assert "great" in result
        assert "action" in result
        assert "hero" in result
        assert "alicename" in result
        assert "janedirector" in result

    def test_empty_fields_no_crash(self):
        row = self._row()
        assert build_tags(row) == ""

    def test_multi_word_names_stay_single_token(self):
        row = self._row(cast=["TomHanks"], director=["StevenSpielberg"])
        result = build_tags(row)
        assert "tomhanks" in result.split()
        assert "stevenspielberg" in result.split()


class TestStemText:
    def test_loved_loving_same_stem(self):
        a = stem_text("loving")
        b = stem_text("loved")
        assert a == b

    def test_lowercases(self):
        assert stem_text("Action") == stem_text("action")

    def test_empty_string(self):
        assert stem_text("") == ""


# ─────────────────────────────────────────────────────────────────────────────
# inference helpers
# ─────────────────────────────────────────────────────────────────────────────

from recommender.inference import recommend


def _make_fixtures(n: int = 10):
    """Return a dummy movies_df and identity-ish similarity matrix."""
    df = pd.DataFrame({
        "movie_id": range(n),
        "title":    [f"Movie {i}" for i in range(n)],
    })
    # Similarity: movie 0 is most similar to 1,2,3,4,5 in that order
    sim = np.eye(n) * 0.1
    for i in range(n):
        for j in range(n):
            sim[i, j] = 1.0 / (abs(i - j) + 1)
    return df, sim


class TestRecommend:
    def test_returns_exactly_five(self):
        df, sim = _make_fixtures(10)
        results = recommend("Movie 0", df, sim, n=5)
        assert len(results) == 5

    def test_excludes_query_movie(self):
        df, sim = _make_fixtures(10)
        results = recommend("Movie 0", df, sim, n=5)
        titles = [r["title"] for r in results]
        assert "Movie 0" not in titles

    def test_result_keys(self):
        df, sim = _make_fixtures(10)
        result = recommend("Movie 0", df, sim, n=5)[0]
        assert "title" in result
        assert "movie_id" in result
        assert "poster_url" in result

    def test_no_duplicates(self):
        df, sim = _make_fixtures(10)
        results = recommend("Movie 0", df, sim, n=5)
        titles = [r["title"] for r in results]
        assert len(titles) == len(set(titles))

    def test_stable_order(self):
        df, sim = _make_fixtures(10)
        r1 = [r["title"] for r in recommend("Movie 5", df, sim)]
        r2 = [r["title"] for r in recommend("Movie 5", df, sim)]
        assert r1 == r2

    def test_invalid_title_raises(self):
        df, sim = _make_fixtures(5)
        with pytest.raises(ValueError, match="not found"):
            recommend("Unknown Film", df, sim)

    def test_poster_url_none_without_api_key(self):
        df, sim = _make_fixtures(10)
        results = recommend("Movie 0", df, sim, n=5, api_key=None)
        assert all(r["poster_url"] is None for r in results)


# ─────────────────────────────────────────────────────────────────────────────
# Integration smoke test
# ─────────────────────────────────────────────────────────────────────────────

class TestIntegration:
    """
    Skipped automatically when raw CSVs are absent — safe to run in CI
    after the dataset is placed in data/raw/.
    """

    @pytest.fixture(scope="class")
    def artifacts(self):
        movies_path  = "data/raw/tmdb_5000_movies.csv"
        credits_path = "data/raw/tmdb_5000_credits.csv"
        pytest.importorskip("sklearn")   # ensure sklearn available

        from pathlib import Path
        if not (Path(movies_path).exists() and Path(credits_path).exists()):
            pytest.skip("Raw CSVs not present — skipping integration test")

        from recommender.train import build_artifacts
        return build_artifacts(movies_path, credits_path, out_dir="/tmp/test_artifacts")

    def test_movies_nonempty(self, artifacts):
        movies_df, _ = artifacts
        assert len(movies_df) > 0

    def test_similarity_square_and_matches_rows(self, artifacts):
        movies_df, sim = artifacts
        n = len(movies_df)
        assert sim.shape == (n, n)

    def test_recommend_end_to_end(self, artifacts):
        movies_df, sim = artifacts
        title = movies_df["title"].iloc[0]
        results = recommend(title, movies_df, sim, n=5)
        assert len(results) == 5
        assert all(r["title"] != title for r in results)
