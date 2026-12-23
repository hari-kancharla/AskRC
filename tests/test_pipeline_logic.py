"""Unit tests for the data pipeline (build_items_from_squad) using fakes."""

import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.research.data_pipeline import build_items_from_squad


class FakeRetriever:
    def __init__(self, pairs):
        self.pairs = pairs

    def retrieve(self, query, top_k=None):
        return self.pairs[:top_k]


class FakeReader:
    def __init__(self):
        self.n = 0

    def predict(self, question, passage):
        if "Shakespeare" in passage:
            return {"answer_text": "Shakespeare", "confidence": 0.9,
                    "no_answer_prob": 0.1, "is_no_answer": False}
        return {"answer_text": "", "confidence": 0.1,
                "no_answer_prob": 0.8, "is_no_answer": True}


def test_build_items_answerable():
    examples = [
        {"id": "1", "question": "who wrote hamlet",
         "context": "Shakespeare wrote Hamlet in 1600.",
         "answers": {"text": ["Shakespeare"], "answer_start": [0]}},
    ]
    retriever = FakeRetriever([
        (0, "Shakespeare wrote Hamlet in 1600.", 0.9, 0.8, 0.85),
        (1, "Cats are cute.", 0.1, 0.2, 0.05),
    ])
    items = build_items_from_squad(examples, retriever, FakeReader(),
                                   top_k=2, max_items=1)
    assert len(items) == 1
    it = items[0]
    assert it["answerable"] is True
    assert it["answer_correct"] == 1
    assert it["support_labels"] == [1, 0]
    assert it["useful_labels"] == [1, 0]
    assert it["reader_answers"] == ["Shakespeare", ""]


def test_build_items_unanswerable():
    examples = [
        {"id": "2", "question": "where is the invisible unicorn",
         "context": "Cats are cute.",
         "answers": {"text": [], "answer_start": []},
         "is_impossible": True},
    ]
    retriever = FakeRetriever([
        (0, "Cats are cute.", 0.1, 0.2, 0.05),
    ])
    items = build_items_from_squad(examples, retriever, FakeReader(),
                                   top_k=1, max_items=1)
    it = items[0]
    assert it["answerable"] is False
    assert it["answer_correct"] == 1  # abstaining (empty answer) counts correct
    assert it["support_labels"] == [0]
