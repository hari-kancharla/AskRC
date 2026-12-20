"""Full RAG + CERV inference pipeline.

Ties together: hybrid retriever -> DistilBERT reader -> CERV module ->
(answer | abstain). This is the research system under test.

All components are device-agnostic and CPU-trainable; swap in larger encoders
and a GPU for scaled experiments.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from .cerv_module import CERVModule
from .reader import DistilBERTReader
from .retriever import HybridRetriever


class RAGPipeline:
    """Retrieve -> Reader -> CERV -> (answer or abstain).

    The CERV module supplies a calibrated confidence and a learn-to-abstain
    decision. When CERV is not available, falls back to reader confidence
    (MaxProb baseline).
    """

    def __init__(self, retriever: HybridRetriever, reader: DistilBERTReader,
                 cerv: Optional[CERVModule] = None,
                 cerv_tokenizer=None, abstain_threshold: float = 0.5,
                 top_k: int = 10, device: str = "cpu"):
        self.retriever = retriever
        self.reader = reader
        self.cerv = cerv
        self.cerv_tokenizer = cerv_tokenizer
        self.abstain_threshold = abstain_threshold
        self.top_k = top_k
        self.device = device

    def answer(self, question: str,
               return_details: bool = False) -> Dict:
        """Answer a single question; abstain if CERV confidence < threshold."""
        # 1. Retrieve
        retrieved = self.retriever.retrieve(question, top_k=self.top_k)
        passage_texts = [r[1] for r in retrieved]
        fused_scores = [r[4] for r in retrieved]
        fs = np.array(fused_scores)
        order = np.argsort(-fs)
        ranks = [0] * len(retrieved)
        for r_pos, idx in enumerate(order):
            ranks[idx] = r_pos
        margin = float(fs[order[0]] - fs[order[1]]) if len(fs) >= 2 else 0.0
        margins = [margin] * len(retrieved)

        # 2. Reader predictions per passage
        reader_outputs = []
        reader_answers = []
        reader_conf = []
        reader_no_answer = []
        for r in retrieved:
            out = self.reader.predict(question, r[1])
            reader_outputs.append(out)
            reader_answers.append(out["answer_text"])
            reader_conf.append(out["confidence"])
            reader_no_answer.append(out["no_answer_prob"])

        # 3. CERV calibrated confidence + abstention
        if self.cerv is not None:
            pred = self.cerv.predict_single(
                question=question,
                passages=passage_texts,
                reader_outputs=reader_outputs,
                retrieval_scores=fused_scores,
                retrieval_ranks=ranks,
                score_margins=margins,
                tokenizer=self.cerv_tokenizer,
                threshold=self.abstain_threshold,
                max_seq_len=384,
            )
            confidence = pred.confidence
            abstain = pred.abstain
            answer_text = pred.answer_text
            cerv_info = {
                "usefulness_scores": pred.usefulness_scores,
                "support_scores": pred.support_scores,
                "weights": pred.weights,
                "reader_confidence": pred.reader_confidence,
                "no_answer_prob": pred.no_answer_prob,
            }
        else:
            # Fallback: MaxProb (reader confidence on best passage)
            best_idx = int(np.argmax(reader_conf)) if reader_conf else 0
            confidence = reader_conf[best_idx] if reader_conf else 0.0
            abstain = confidence < self.abstain_threshold
            answer_text = reader_answers[best_idx] if not abstain else ""
            cerv_info = {}

        result = {
            "question": question,
            "answer": answer_text,
            "abstain": bool(abstain),
            "confidence": float(confidence),
            "n_retrieved": len(passage_texts),
        }
        if return_details:
            result["retrieved"] = [{"passage": r[1], "fused_score": r[4]}
                                   for r in retrieved]
            result["reader_outputs"] = reader_outputs
            result["cerv"] = cerv_info
        return result

    def answer_batch(self, questions: List[str],
                     return_details: bool = False) -> List[Dict]:
        return [self.answer(q, return_details=return_details) for q in questions]


class UncertaintyReader:
    """Wrapper around DistilBERTReader offering MaxProb, MC-dropout, and
    temperature-scaled confidences for baseline comparisons."""

    def __init__(self, reader: DistilBERTReader, temperature: float = 1.0,
                 mc_samples: int = 10):
        self.reader = reader
        self.temperature = temperature
        self.mc_samples = mc_samples

    def maxprob_confidence(self, question: str, passage: str) -> float:
        out = self.reader.predict(question, passage)
        return float(out["confidence"])

    @staticmethod
    def _dropout_predict(reader: DistilBERTReader, question: str,
                         passage: str, mc_samples: int) -> List[float]:
        """Run the reader's QA model with dropout enabled mc_samples times."""
        import torch
        reader.model.train()  # enable dropout
        confs = []
        with torch.no_grad():
            for _ in range(mc_samples):
                out = reader.predict(question, passage)
                confs.append(float(out["confidence"]))
        reader.model.eval()
        return confs

    def mc_dropout_confidence(self, question: str, passage: str,
                              mode: str = "mean") -> float:
        """MC-dropout uncertainty: mean confidence or entropy across samples."""
        confs = self._dropout_predict(self.reader, question, passage,
                                      self.mc_samples)
        confs = np.array(confs)
        if mode == "mean":
            return float(confs.mean())
        elif mode == "entropy":
            # predictive entropy of the answer distribution
            p = confs.mean()
            if p <= 0 or p >= 1:
                return 0.0
            return -float(p * np.log(p) + (1 - p) * np.log(1 - p))
        elif mode == "variance":
            return float(confs.var())
        return float(confs.mean())

    def temperature_confidence(self, question: str, passage: str) -> float:
        """Reader confidence scaled by temperature (post-hoc calibration)."""
        out = self.reader.predict(question, passage)
        c = float(out["confidence"])
        # Apply temperature to logit-space: sigmoid(logit / T)
        import math
        logit = math.log(max(c, 1e-9) / max(1 - c, 1e-9))
        scaled = 1.0 / (1.0 + math.exp(-logit / max(self.temperature, 1e-6)))
        return float(scaled)
