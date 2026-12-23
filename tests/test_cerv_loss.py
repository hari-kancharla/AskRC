"""Unit test for CERVModule.compute_loss (joint multi-task objective).

Documented semantics (as implemented): each per-passage BCE term is
mean-reduced over its own elements, and the calibration term is the
mean over items of (c - y)^2.
"""

import math
import sys
import os

import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.research.cerv_module import CERVModule


def test_compute_loss_value():
    fake = object()  # compute_loss does not use self
    outputs = {
        "u": torch.tensor([0.9, 0.2]),
        "v": torch.tensor([0.8, 0.3]),
        "confidence": torch.tensor([0.7]),
    }
    support_labels = torch.tensor([1.0, 0.0])
    useful_labels = torch.tensor([1.0, 0.0])
    answer_correct = torch.tensor([1.0])

    loss_dict = CERVModule.compute_loss(
        fake, outputs, support_labels, useful_labels, answer_correct)

    bce_v = [-math.log(0.8), -math.log(1 - 0.3)]      # v vs z
    bce_u = [-math.log(0.9), -math.log(1 - 0.2)]    # u vs y
    expected = (sum(bce_v) / 2 + sum(bce_u) / 2
                + (0.7 - 1.0) ** 2)
    assert abs(loss_dict["loss"].item() - expected) < 1e-5
    assert abs(loss_dict["support_loss"] - sum(bce_v) / 2) < 1e-6
    assert abs(loss_dict["useful_loss"] - sum(bce_u) / 2) < 1e-6
    assert abs(loss_dict["calib_loss"] - (0.7 - 1.0) ** 2) < 1e-6
