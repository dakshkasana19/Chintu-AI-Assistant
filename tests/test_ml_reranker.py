from __future__ import annotations

from pathlib import Path

import numpy as np

from chintu.rag import MLAssistedReranker, SearchResult


class _Classifier:
    classes_ = [0, 1]


class _FakeModel:
    named_steps = {"classifier": _Classifier()}

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        return np.asarray(
            [
                [0.1, 0.9] if "title: B" in text else [0.9, 0.1]
                for text in texts
            ]
        )


def _result(title: str, extract: str) -> SearchResult:
    return SearchResult(
        title=title,
        extract=extract,
        url=f"https://example.com/{title.lower()}",
        source="test",
    )


def test_ml_model_breaks_bm25_ties() -> None:
    reranker = MLAssistedReranker(
        Path("missing-model.joblib"),
        model=_FakeModel(),
    )

    ranked = reranker.rank(
        "what is alpha",
        [
            _result("A", "A passage about oranges and fruit."),
            _result("B", "A passage about bananas and fruit."),
        ],
    )

    assert ranked[0].source_result.title == "B"
    assert ranked[0].score == ranked[1].score == 0.0


def test_ml_model_does_not_override_a_strict_bm25_order() -> None:
    reranker = MLAssistedReranker(
        Path("missing-model.joblib"),
        model=_FakeModel(),
    )

    ranked = reranker.rank(
        "what is alpha",
        [
            _result("A", "Alpha is a relevant topic in this explanatory passage."),
            _result("B", "A passage about bananas and fruit."),
        ],
    )

    assert ranked[0].source_result.title == "A"
    assert ranked[0].score > ranked[1].score


def test_missing_model_falls_back_to_bm25(tmp_path: Path) -> None:
    reranker = MLAssistedReranker(tmp_path / "missing-model.joblib")

    ranked = reranker.rank(
        "what is alpha",
        [
            _result("A", "A passage about oranges and fruit."),
            _result("B", "Alpha is a relevant topic in this explanatory passage."),
        ],
    )

    assert ranked[0].source_result.title == "B"
