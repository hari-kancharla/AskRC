"""Unit tests for CERVModule.forward passage grouping (item_offsets fix).

Uses a stub encoder so no model download is needed. The key property:
for a batch with n_items questions and k_i passages per question,
item i's u/v/cls are sliced to rows [offset_i, offset_{i+1}).
"""

import sys
import os

import torch
import torch.nn as nn

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.research.cerv_module import CERVModule


class StubEncoder(nn.Module):
    """Returns fixed u, v, cls per row (independent of input)."""

    def __init__(self, u, v, cls):
        super().__init__()
        self.u = torch.tensor(u, dtype=torch.float32)
        self.v = torch.tensor(v, dtype=torch.float32)
        self.cls = torch.tensor(cls, dtype=torch.float32)

    def forward(self, input_ids, attention_mask):
        n = input_ids.shape[0]
        return self.u[:n], self.v[:n], self.cls[:n]


class FakeCERV:
    """Minimal stand-in for CERVModule (forward only touches these)."""

    def __init__(self, encoder):
        self.encoder = encoder
        self.tau_u = 1.0
        self.conf_head = nn.Linear(4 + 8, 1)


def make_fake():
    return FakeCERV(StubEncoder(
        u=[0.9, 0.2, 0.5],
        v=[0.8, 0.3, 0.6],
        cls=[[1.0, 0.0, 0.0, 0.0],
             [0.0, 1.0, 0.0, 0.0],
             [0.0, 0.0, 1.0, 0.0]],
    ))


def make_inputs():
    input_ids = torch.randint(0, 100, (3, 8))
    attention_mask = torch.ones(3, 8)
    # two items: item0 has 2 rows (0,1), item1 has 1 row (2)
    offsets = [0, 2, 3]
    reader_confidence = torch.tensor([0.9, 0.4, 0.7])
    reader_no_answer_prob = torch.tensor([0.1, 0.2, 0.05])
    retrieval_scores = torch.tensor([0.9, 0.1, 0.5])
    retrieval_ranks = torch.tensor([0.0, 1.0, 0.0])
    score_margins = torch.tensor([0.8, 0.0, 0.0])
    return input_ids, attention_mask, offsets, reader_confidence, \
        reader_no_answer_prob, retrieval_scores, retrieval_ranks, score_margins


def test_forward_groups_items_by_offsets():
    fake = make_fake()
    (input_ids, attention_mask, offsets, rc, rn, rs, rr, sm) = make_inputs()
    out = CERVModule.forward(
        fake, input_ids, attention_mask, offsets,
        reader_confidence=rc,
        reader_no_answer_prob=rn,
        retrieval_scores=rs,
        retrieval_ranks=rr,
        score_margins=sm,
        n_items=2,
    )
    # One confidence per item
    assert out["confidence"].shape[0] == 2
    # item_weights: item0 has 2 passages, item1 has 1
    w0 = out["item_weights"][0]
    w1 = out["item_weights"][1]
    assert w0.shape[0] == 2
    assert torch.allclose(w0.sum(), torch.tensor(1.0))
    # softmax of a single element is exactly 1
    assert torch.allclose(w1, torch.tensor([1.0]))
    # u/v sliced per item: item0 -> u[0:2], item1 -> u[2:3]
    assert out["u"].shape[0] == 3
    assert out["v"].shape[0] == 3
