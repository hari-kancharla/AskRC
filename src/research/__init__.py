"""AskRC Research — CERV: Calibrated Evidence-Aware Retrieval-Verification.

Original research system for selective, calibrated Retrieval-Augmented Question
Answering. Jointly trains a lightweight bidirectional-encoder module that
(1) re-scores retrieved passages by answer usefulness, (2) verifies whether
retrieved evidence supports a candidate answer, and (3) outputs a calibrated
confidence driving a learn-to-abstain decision.

Designed to train on CPU (DistilBERT-scale) and scale to external GPU
infrastructure. All components device-agnostic (torch.device).
"""

__version__ = "0.1.0"
