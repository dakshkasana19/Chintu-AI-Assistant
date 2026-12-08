from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Mapping, Protocol, Sequence, cast

import joblib
import numpy as np
from numpy.typing import NDArray

from .reranker import BM25Reranker, ScoredPassage
from .sources import SearchResult

logger = logging.getLogger("chintu.rag.ml_reranker")


class _Classifier(Protocol):
    classes_: Sequence[int]


class _ProbabilityModel(Protocol):
    named_steps: Mapping[str, _Classifier]

    def predict_proba(self, texts: list[str]) -> NDArray[np.float64]: ...


class MLAssistedReranker:
    """Use the trained ranker to break BM25 ties without overriding its scores."""

    def __init__(
        self,
        model_path: Path,
        bm25: BM25Reranker | None = None,
        model: _ProbabilityModel | None = None,
    ) -> None:
        self.bm25 = bm25 or BM25Reranker()
        self.model = model
        if self.model is None and model_path.is_file():
            loaded_model: object = joblib.load(model_path)
            if not callable(getattr(loaded_model, "predict_proba", None)):
                raise TypeError(f"Trained passage ranker has no predict_proba: {model_path}")
            self.model = cast(_ProbabilityModel, loaded_model)

        self._positive_index: int | None = None
        if self.model is not None:
            classifier = self.model.named_steps.get("classifier")
            if classifier is None:
                raise ValueError("Trained passage ranker is missing its classifier")
            try:
                self._positive_index = list(classifier.classes_).index(1)
            except ValueError as exc:
                raise ValueError(
                    "Trained passage ranker does not include the relevant class"
                ) from exc
        else:
            logger.warning(
                "Trained passage ranker not found at %s; using BM25 only",
                model_path,
            )

    def rank(self, query: str, results: Sequence[SearchResult]) -> list[ScoredPassage]:
        ranked = self.bm25.rank(query, results)
        if self.model is None or self._positive_index is None or len(ranked) < 2:
            return ranked

        source_results: dict[tuple[str, str, str], SearchResult] = {}
        for item in ranked:
            source = item.source_result
            source_results.setdefault(
                (source.url, source.title, source.extract),
                source,
            )
        keys = list(source_results)
        probabilities = self.model.predict_proba(
            [
                f"query: {query}\ntitle: {source_results[key].title}"
                f"\npassage: {source_results[key].extract}"
                for key in keys
            ]
        )
        if probabilities.ndim != 2 or probabilities.shape[0] != len(keys):
            raise ValueError("Trained passage ranker returned an invalid probability matrix")
        score_by_source: dict[tuple[str, str, str], float] = {}
        for key, row in zip(keys, probabilities):
            score = float(row[self._positive_index])
            if not math.isfinite(score) or not 0.0 <= score <= 1.0:
                raise ValueError("Trained passage ranker returned an invalid probability")
            score_by_source[key] = score

        indexed = list(enumerate(ranked))
        indexed.sort(
            key=lambda pair: (
                -pair[1].score,
                -score_by_source[
                    (
                        pair[1].source_result.url,
                        pair[1].source_result.title,
                        pair[1].source_result.extract,
                    )
                ],
                pair[0],
            )
        )
        return [item for _, item in indexed]
