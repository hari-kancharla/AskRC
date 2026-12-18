"""Hybrid retrieval: BM25 (lexical) + dense (MiniLM) with Reciprocal Rank Fusion.

CPU-friendly, deterministic, and device-agnostic. Builds a searchable index over
a corpus of passages and returns top-k passages per question with scores.
"""

from __future__ import annotations

import json
import os
import pickle
from typing import Dict, List, Optional, Tuple

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer


class HybridRetriever:
    """BM25 + dense retrieval fused with Reciprocal Rank Fusion (RRF).

    Parameters
    ----------
    passages : list of str
        The corpus passages (indexed 0..n-1).
    top_k : int
        Number of passages to return per query.
    dense_model_name : str
        Sentence-Transformers model for dense encoding.
    rrf_k : int
        RRF constant.
    bm25_weight, dense_weight : float
        Fusion weights (must sum to 1). With RRF we actually fuse ranks; weights
        let us blend the normalized raw scores as a fallback/ablation.
    """

    def __init__(
        self,
        passages: List[str],
        top_k: int = 10,
        dense_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        rrf_k: int = 60,
        bm25_weight: float = 0.5,
        dense_weight: float = 0.5,
        device: str = "cpu",
    ):
        self.passages = list(passages)
        self.top_k = top_k
        self.rrf_k = rrf_k
        self.bm25_weight = bm25_weight
        self.dense_weight = dense_weight
        self.device = device

        # Tokenize for BM25
        self._tokenized = [p.lower().split() for p in self.passages]
        self.bm25 = BM25Okapi(self._tokenized)

        # Dense encoder (lazy: encode corpus on first index() call)
        self.dense_model = SentenceTransformer(dense_model_name, device=device)
        self.dense_model.eval()
        self._passage_embeddings: Optional[np.ndarray] = None
        self._indexed = False

    def index(self, encode_batch_size: int = 32) -> None:
        """Pre-compute dense embeddings for the whole corpus (once)."""
        if self._indexed:
            return
        self._passage_embeddings = self.dense_model.encode(
            self.passages,
            batch_size=encode_batch_size,
            convert_to_numpy=True,
            show_progress_bar=False,
            normalize_embeddings=True,
        )
        self._indexed = True

    # -- scoring helpers -------------------------------------------------

    def _bm25_scores(self, query: str) -> np.ndarray:
        tokenized_q = query.lower().split()
        return np.array(self.bm25.get_scores(tokenized_q), dtype=np.float64)

    def _dense_scores(self, query: str) -> np.ndarray:
        if not self._indexed:
            self.index()
        q_emb = self.dense_model.encode(
            [query], convert_to_numpy=True, normalize_embeddings=True,
        )[0]
        # cosine similarity (embeddings already normalized)
        return self._passage_embeddings @ q_emb

    def _rrf(self, bm25_rank: np.ndarray, dense_rank: np.ndarray) -> np.ndarray:
        """Reciprocal Rank Fusion over two rank arrays (0-based rank)."""
        n = len(self.passages)
        scores = np.zeros(n, dtype=np.float64)
        # rank arrays: position of each passage id in the sorted order
        bm25_pos = np.empty(n, dtype=np.float64)
        dense_pos = np.empty(n, dtype=np.float64)
        bm25_pos[bm25_rank] = np.arange(n)
        dense_pos[dense_rank] = np.arange(n)
        scores += 1.0 / (self.rrf_k + bm25_pos + 1.0)
        scores += 1.0 / (self.rrf_k + dense_pos + 1.0)
        return scores

    def retrieve(self, query: str, top_k: Optional[int] = None) -> List[Tuple[int, str, float, float, float]]:
        """Retrieve top-k passages for a query.

        Returns a list of (passage_id, passage_text, bm25_score, dense_score,
        fused_score) sorted by fused score descending.
        """
        k = top_k or self.top_k
        bm25_scores = self._bm25_scores(query)
        dense_scores = self._dense_scores(query)

        bm25_rank = np.argsort(-bm25_scores, kind="mergesort")
        dense_rank = np.argsort(-dense_scores, kind="mergesort")

        fused = self._rrf(bm25_rank, dense_rank)

        top_ids = np.argsort(-fused, kind="mergesort")[:k]
        results = []
        for pid in top_ids:
            pid = int(pid)
            results.append((
                pid,
                self.passages[pid],
                float(bm25_scores[pid]),
                float(dense_scores[pid]),
                float(fused[pid]),
            ))
        return results

    # -- persistence ------------------------------------------------------

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        payload = {
            "passages": self.passages,
            "top_k": self.top_k,
            "dense_model_name": self.dense_model_name if hasattr(self, "dense_model_name") else "sentence-transformers/all-MiniLM-L6-v2",
            "rrf_k": self.rrf_k,
            "bm25_weight": self.bm25_weight,
            "dense_weight": self.dense_weight,
            "device": self.device,
            "passage_embeddings": self._passage_embeddings,
            "indexed": self._indexed,
        }
        with open(path, "wb") as f:
            pickle.dump(payload, f)

    @classmethod
    def load(cls, path: str, device: str = "cpu") -> "HybridRetriever":
        with open(path, "rb") as f:
            payload = pickle.load(f)
        obj = cls(
            passages=payload["passages"],
            top_k=payload["top_k"],
            dense_model_name=payload.get("dense_model_name", "sentence-transformers/all-MiniLM-L6-v2"),
            rrf_k=payload["rrf_k"],
            bm25_weight=payload["bm25_weight"],
            dense_weight=payload["dense_weight"],
            device=device,
        )
        obj._passage_embeddings = payload["passage_embeddings"]
        obj._indexed = bool(payload.get("indexed", False))
        return obj
