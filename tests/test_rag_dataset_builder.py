from __future__ import annotations

import csv
from pathlib import Path

from scripts.build_rag_dataset import (
    DATA_DIR,
    MANIFEST_PATH,
    _apply_train_validation_review_draft,
    _apply_reviewed_annotations,
    _build_examples,
    _read_approved_topic_groups,
    _read_jsonl,
    _write_question_catalog,
)


def test_candidate_passages_stay_within_their_query_split() -> None:
    topics = _read_jsonl(MANIFEST_PATH)
    examples = _build_examples(topics)
    topic_splits = {
        str(example["topic_group"]): str(example["split"])
        for example in examples
    }

    for example in examples:
        for candidate in example["candidate_labels"]:
            topic_id = str(candidate["passage_id"])[2:]
            assert topic_splits[topic_id] == example["split"]


def test_question_catalog_has_one_traceable_row_per_topic(tmp_path: Path) -> None:
    topics = _read_jsonl(MANIFEST_PATH)
    examples = _build_examples(topics)
    passages = {
        str(passage["topic_id"]): passage
        for passage in _read_jsonl(MANIFEST_PATH.parent / "expanded_passages.jsonl")
    }
    catalog_path = tmp_path / "questions.csv"

    _write_question_catalog(catalog_path, topics, passages, examples)

    with catalog_path.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 100
    assert len({row["topic_id"] for row in rows}) == 100
    assert rows[0]["question"] == topics[0]["query"]
    revision_id = str(passages[str(topics[0]["topic_id"])]["revision_id"])
    assert rows[0]["source_url"].endswith(revision_id)


def test_approved_overrides_update_both_paired_test_bundles() -> None:
    topics = _read_jsonl(MANIFEST_PATH)
    examples = _build_examples(topics)
    overrides = _read_jsonl(DATA_DIR / "reviewed_label_overrides.jsonl")
    approved_topics = _read_approved_topic_groups(
        DATA_DIR / "test_label_review_draft.csv"
    )

    reviewed = _apply_reviewed_annotations(examples, overrides, approved_topics)
    by_topic = {
        topic_id: [
            example for example in reviewed if example["topic_group"] == topic_id
        ]
        for topic_id in approved_topics
    }

    assert len(by_topic["g20"]) == 2
    assert len(by_topic["h16"]) == 2
    for example in by_topic["g20"]:
        sahara = next(
            candidate
            for candidate in example["candidate_labels"]
            if candidate["passage_id"] == "p-g07"
        )
        assert sahara["relevance"] == 1
        assert example["annotation_status"] == "user_approved_provisional"
    for example in by_topic["h16"]:
        renaissance = next(
            candidate
            for candidate in example["candidate_labels"]
            if candidate["passage_id"] == "p-h06"
        )
        assert renaissance["relevance"] == 0
        assert example["annotation_status"] == "user_approved_provisional"


def test_assistant_review_adds_candidates_and_updates_answerability() -> None:
    topics = _read_jsonl(MANIFEST_PATH)
    examples = _build_examples(topics)
    train_topics = list(
        dict.fromkeys(
            str(example["topic_group"])
            for example in examples
            if example["split"] == "train"
        )
    )
    topic_id, candidate_topic_id = train_topics[:2]
    review_rows = [
        {
            "topic_id": topic_id,
            "split": "train",
            "candidate_passage_id": f"p-{candidate_topic_id}",
            "candidate_origin": "bm25_distractor",
            "assistant_proposed_relevance": "3",
            "review_status": "assistant_provisional_not_user_approved",
        }
    ]

    reviewed = _apply_train_validation_review_draft(examples, review_rows)
    paired = [example for example in reviewed if example["topic_group"] == topic_id]

    assert len(paired) == 2
    for example in paired:
        candidate = next(
            candidate
            for candidate in example["candidate_labels"]
            if candidate["passage_id"] == f"p-{candidate_topic_id}"
        )
        assert candidate["relevance"] == 3
        assert candidate["origin"] == "assistant_provisional:bm25_distractor"
        assert example["annotation_status"] == "assistant_provisional_review"
        assert example["answerability"] == "answerable"
        assert f"p-{candidate_topic_id}" in example["supporting_passage_ids"]
