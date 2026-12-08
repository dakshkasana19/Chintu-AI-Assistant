# RAG dataset

These files are a prototype dataset for Chintu's passage-ranking and answerability models. They are not large enough to support claims of reliable real-world performance. The 15 held-out test topics have user-approved provisional labels; train and validation include assistant-proposed judgments that have not been independently reviewed.

## Files and schema

- `pilot_passages.jsonl`: one source passage per line. Each record includes a stable passage ID, text, page URL, Wikipedia revision ID, retrieval date, attribution, and license.
- `pilot_queries.jsonl`: one question per line, candidate passage IDs with graded relevance labels, an answerability label, and the passage IDs that support an answer.
- `topic_manifest.jsonl`: 100 curated topics, questions, categories, and selected hard-negative topics.
- `questions.csv`: a readable, spreadsheet-friendly list of the 100 questions, their topic/category, source revision URL, and split.
- `annotation_review.csv`: a review sheet with each matched source, its current curated hard negative, and the strongest same-split BM25 distractor. Human-review columns are intentionally blank; this file does not change training labels.
- `train_validation_label_review_draft.csv`: 94 assistant-proposed relevance judgments for train/validation hard-negative and positive-score BM25 candidates. The suggestions were applied to the expanded bundles at the user's direction, remain explicitly unapproved, and are not independent human annotations.
- `test_label_review_draft.csv`: assistant-proposed judgments for the 15 held-out questions and paired evidence bundles. The user approved these provisionally; the test labels are marked accordingly.
- `reviewed_label_overrides.jsonl`: approved test-set changes: the Renaissance passage is unrelated to the Olympics question, and a BM25-retrieved Sahara passage is a related-but-insufficient Arctic Ocean distractor.
- `expanded_passages.jsonl`: one Wikipedia summary passage for each manifest topic.
- `expanded_queries.jsonl`: 200 evidence bundles (supported and evidence-missing per question), with 677 candidate labels. Train/validation bundles touched by the review are marked `assistant_provisional_review`; the test topics retain their user-approved provisional status.
- `model_evaluation.json`: preliminary held-out metrics for the TF-IDF/logistic-regression models and existing BM25/grounding baselines.
- [`build_rag_dataset.py`](../../scripts/build_rag_dataset.py): regenerates the expanded files using the Wikipedia API and a fixed random seed.
- [`audit_rag_dataset.py`](../../scripts/audit_rag_dataset.py): creates the review sheet locally from the dataset without network access.
- [`train_rag_models.py`](../../scripts/train_rag_models.py): trains the local prototype models without paid services or API keys.

The 100-row `questions.csv` is the professor-friendly question list. From the project root, activate the project virtual environment and run `python -m scripts.train_rag_models` to retrain. Model files are written under the Git-ignored `models/rag/` directory.

The expanded data has 100 answerable and 100 insufficient bundles, with 70/15/15 topic groups in train/validation/test. All candidates in a bundle come from that bundle's split; the paired supported and evidence-missing bundles for a question remain together. Train/validation labels include assistant-provisional suggestions and still need human review. The test-set review applies to all 15 test groups. There are no conflicting-evidence examples yet.

Relevance is graded from `0` to `3`:

- `0`: unrelated or does not help answer the question.
- `1`: topically related, but does not substantively support the answer.
- `2`: partially useful; it supports only part of the answer.
- `3`: directly answers or materially supports the answer.

Answerability is assessed for the candidate evidence bundle, not for all knowledge available on the internet:

- `answerable`: the listed supporting passages jointly provide enough evidence.
- `insufficient`: the bundle does not answer the question.
- `conflicting`: the bundle contains material evidence that disagrees. This class is not yet represented in the pilot.

Keep all candidate passages and paired evidence conditions within their topic group's split. Splitting individual passage pairs can leak evidence between train and held-out evaluation.

## Provenance and license

The passages are short excerpts from the cited English Wikipedia article summaries. They are attributed to Wikipedia contributors and linked to the exact article revision used. Wikipedia text is available under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/); these excerpts retain that attribution and license. Each passage's `source_url` contains its revision ID.

The pilot's `p-tv-season` passage was an observed wrong-topic Wikipedia hit for the related query "What causes seasons on Earth?" It is reused as a hard negative for `q-season-definition`. The expanded passages are short excerpts from the cited Wikipedia summaries. Hard negatives are manually selected; random negatives are selected from other categories. A hard-negative pair that crosses a split boundary is not used. Neither dataset represents a full multi-source search distribution.

The train/validation review draft assesses the excerpts themselves, not just lexical overlap. Its proposed labels are assistant-generated, remain unapproved, and are not independently fact-checked gold judgments.

Most expanded labels are constructed from the matched source and curated negatives, not independently human-judged relevance. User-approved test labels are provisional, not expert fact-checks. The data is useful for validating the training/evaluation pipeline, but does not by itself establish that a learned model will improve answer quality.

Run `python -m scripts.audit_rag_dataset` from the project root to regenerate `annotation_review.csv`. The audit includes the strongest same-split non-source passage with a positive BM25 score, when one exists. These are candidate distractors for human review, not negatives by default: a retrieved passage may still answer the question partially or fully. In the current set, the lexical screen flagged 35 of 58 used curated hard-negative pairs for review, and BM25 ranked a distractor above the matched source for one question ("What is weather?" / "Climate").

## Preliminary model comparison and runtime use

The held-out test contains only 15 ranking questions and 30 answerability bundles. The learned passage ranker reached Hit@1 of 0.27 and the learned answerability classifier reached accuracy of 0.50, versus 1.00 for the BM25/grounding baselines on this generated test set. The learned ranker is integrated as a tie-breaker only: BM25 scores retain priority, and the model cannot override a strictly higher BM25 score. This preserves existing ranking and grounding behavior while allowing the trained model to order BM25 ties. If the checkpoint is absent, Chintu logs a warning and uses BM25 alone. The answerability classifier is trained and evaluated but is not used to gate answers because it underperforms the baseline. These small, generated-set results do not establish real-world answer quality.
