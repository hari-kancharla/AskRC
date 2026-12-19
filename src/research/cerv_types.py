"""Data types for the CERV module."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import torch
from torch.utils.data import Dataset


@dataclass
class CERVPrediction:
    """Output of the CERV module for one question."""

    confidence: float          # calibrated confidence c in [0, 1]
    abstain: bool              # True if confidence < threshold
    answer_text: str           # candidate answer from reader
    passage_id: int            # id of passage the answer came from
    usefulness_scores: List[float]   # u_i per retrieved passage
    support_scores: List[float]      # v_i per retrieved passage
    weights: List[float]             # alpha_i usefulness-softmax weights
    reader_confidence: float         # reader's own confidence r
    no_answer_prob: float            # reader no-answer probability


class CERVDataset(Dataset):
    """Dataset for training CERV.

    Each item:
      q: question string
      passages: list of retrieved passage strings (top-k)
      reader_answers: list of reader answer strings (one per passage)
      support_labels: list of int (1 if passage contains gold answer, else 0)
      useful_labels: list of int (1 if passage useful for answering, else 0)
      answer_correct: int (1 if final candidate answer is correct, else 0)
      reader_confidence: list of float reader confidences
      reader_no_answer_prob: list of float reader no-answer probs
      retrieval_scores: list of float fused retrieval scores
      retrieval_ranks: list of int ranks (0 = best)
      score_margins: list of float score margins
    """

    def __init__(self, items: List[Dict]):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def collate_cerv(batch: List[Dict]) -> Dict:
    """Collate a batch of CERV items into tensors + metadata."""
    all_q: List[str] = []
    all_passages: List[str] = []
    all_answers: List[str] = []
    item_offsets: List[int] = [0]
    support_labels: List[int] = []
    useful_labels: List[int] = []
    answer_correct: List[int] = []
    reader_conf: List[float] = []
    reader_no_answer_prob: List[float] = []
    retrieval_scores: List[float] = []
    retrieval_ranks: List[int] = []
    score_margins: List[float] = []

    for item in batch:
        k = len(item["passages"])
        all_q.extend([item["q"]] * k)
        all_passages.extend(item["passages"])
        all_answers.extend(item["reader_answers"])
        support_labels.extend(item["support_labels"])
        useful_labels.extend(item["useful_labels"])
        reader_conf.extend(item["reader_confidence"])
        reader_no_answer_prob.extend(item["reader_no_answer_prob"])
        retrieval_scores.extend(item.get("retrieval_scores", [0.0] * k))
        retrieval_ranks.extend(item.get("retrieval_ranks", list(range(k))))
        score_margins.extend(item.get("score_margins", [0.0] * k))
        item_offsets.append(item_offsets[-1] + k)
        answer_correct.append(item["answer_correct"])

    return {
        "questions": all_q,
        "passages": all_passages,
        "answers": all_answers,
        "item_offsets": item_offsets,
        "support_labels": torch.tensor(support_labels, dtype=torch.float32),
        "useful_labels": torch.tensor(useful_labels, dtype=torch.float32),
        "answer_correct": torch.tensor(answer_correct, dtype=torch.float32),
        "reader_confidence": torch.tensor(reader_conf, dtype=torch.float32),
        "reader_no_answer_prob": torch.tensor(reader_no_answer_prob, dtype=torch.float32),
        "retrieval_scores": torch.tensor(retrieval_scores, dtype=torch.float32),
        "retrieval_ranks": torch.tensor(retrieval_ranks, dtype=torch.float32),
        "score_margins": torch.tensor(score_margins, dtype=torch.float32),
        "n_items": len(batch),
    }
