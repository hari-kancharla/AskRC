"""CERV encoder: bidirectional DistilBERT with usefulness/support/confidence heads."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class CERVEncoder(nn.Module):
    """Bidirectional encoder (DistilBERT) with three prediction heads.

    For each (question, passage, answer) triple encoded as
    [CLS] q [SEP] passage [SEP] answer [SEP], the [CLS] representation is used
    to predict:
      - usefulness u: how useful the passage is for answering the question
      - support    v: whether the passage supports the candidate answer
    A separate calibrated-confidence head lives in CERVModule.
    """

    def __init__(self, model_name: str = "distilbert-base-uncased",
                 hidden: int = 768, device: str = "cpu"):
        super().__init__()
        from transformers import AutoModel
        self.encoder = AutoModel.from_pretrained(model_name)
        self.device = torch.device(device)
        self.to(self.device)
        self.hidden = hidden
        self.model_name = model_name

        self.use_head = nn.Linear(hidden, 1)   # passage usefulness
        self.sup_head = nn.Linear(hidden, 1)   # evidence support

    def forward(self, input_ids, attention_mask):
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True,
        )
        cls = outputs.last_hidden_state[:, 0, :]  # [CLS] representation
        u = torch.sigmoid(self.use_head(cls)).squeeze(-1)   # (n,)
        v = torch.sigmoid(self.sup_head(cls)).squeeze(-1)   # (n,)
        return u, v, cls
