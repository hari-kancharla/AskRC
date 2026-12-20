"""Data pipeline for CERV research.

Builds training/validation/test items from a QA dataset (e.g., SQuAD v2):
  1. Build a hybrid retrieval index over the corpus (passages).
  2. For each question, retrieve top-k passages.
  3. Run the reader over each (question, passage) to get candidate answers.
  4. Derive labels:
       - support_labels[i] = 1 if passage i contains the gold answer span
       - useful_labels[i] = 1 if passage i is useful for answering
       - answer_correct = 1 if the best candidate answer matches gold
  5. Caches retrieval results for reproducibility.

Designed for CPU: pre-computes and caches top-k retrieval per question.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional

import numpy as np

from .retriever import HybridRetriever
from .reader import DistilBERTReader


def normalize_text(s: str) -> str:
    s = s.lower()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def answer_in_passage(answer_text: str, passage: str) -> bool:
    """Heuristic support label: does the passage contain the answer text?"""
    if not answer_text:
        return False
    return normalize_text(answer_text) in normalize_text(passage)


def build_corpus_passages(examples: List[Dict]) -> List[str]:
    """Extract unique passages from SQuAD-style examples (context field)."""
    seen = {}
    for ex in examples:
        ctx = ex.get("context", "")
        if ctx and ctx not in seen:
            seen[ctx] = len(seen)
    return list(seen.keys())


def _em(pred: str, gold: str) -> float:
    return 1.0 if normalize_text(pred) == normalize_text(gold) else 0.0


def _f1(pred: str, gold: str) -> float:
    p_toks = normalize_text(pred).split()
    g_toks = normalize_text(gold).split()
    if not p_toks and not g_toks:
        return 1.0
    if not p_toks or not g_toks:
        return 0.0
    common = set(p_toks) & set(g_toks)
    if not common:
        return 0.0
    prec = len(common) / len(p_toks)
    rec = len(common) / len(g_toks)
    return 2 * prec * rec / (prec + rec)


def build_items_from_squad(squad_examples: List[Dict],
                           retriever: HybridRetriever,
                           reader: DistilBERTReader,
                           top_k: int = 10,
                           max_items: Optional[int] = None) -> List[Dict]:
    """Build CERV items from a list of SQuAD v2 examples.

    Each squad example: {id, question, context, answers, is_impossible}
    """
    items = []
    count = 0
    for ex in squad_examples:
        q = ex["question"]
        qas_id = ex.get("id", str(count))
        context = ex.get("context", "")
        is_impossible = bool(ex.get("is_impossible", False))

        # Gold answer
        answers = ex.get("answers", {}) or {}
        ans_texts = answers.get("text", []) or []
        if is_impossible or not ans_texts:
            gold_answer = ""
            answerable = False
        else:
            gold_answer = ans_texts[0]
            answerable = True

        # Retrieve top-k passages for this question
        retrieved = retriever.retrieve(q, top_k=top_k)
        # retrieved: list of (pid, text, bm25, dense, fused)
        passage_texts = [r[1] for r in retrieved]
        fused_scores = [r[4] for r in retrieved]
        fs = np.array(fused_scores)
        order = np.argsort(-fs)
        ranks = [0] * len(retrieved)
        for r_pos, idx in enumerate(order):
            ranks[idx] = r_pos
        if len(fs) >= 2:
            margin = float(fs[order[0]] - fs[order[1]])
        else:
            margin = 0.0
        margins = [margin] * len(retrieved)

        # Reader predictions per passage + labels
        reader_outputs = []
        reader_answers = []
        reader_conf = []
        reader_no_answer = []
        support_labels = []
        useful_labels = []

        for r in retrieved:
            ptext = r[1]
            out = reader.predict(q, ptext)
            reader_outputs.append(out)
            reader_answers.append(out["answer_text"])
            reader_conf.append(out["confidence"])
            reader_no_answer.append(out["no_answer_prob"])

            sup = 1 if (answerable and answer_in_passage(gold_answer, ptext)) else 0
            support_labels.append(sup)
            is_correct = 0
            if answerable and gold_answer:
                if _em(out["answer_text"], gold_answer) > 0.5 \
                        or _f1(out["answer_text"], gold_answer) > 0.5:
                    is_correct = 1
            useful = 1 if (sup == 1 or is_correct == 1) else 0
            useful_labels.append(useful)

        # Final candidate answer: best by reader confidence among passages
        best_idx = int(np.argmax(reader_conf)) if reader_conf else 0
        best_answer = reader_answers[best_idx] if reader_answers else ""
        if answerable and gold_answer:
            answer_correct = 1 if (_em(best_answer, gold_answer) > 0.5
                                   or _f1(best_answer, gold_answer) > 0.5) else 0
        else:
            answer_correct = 1 if (not best_answer) else 0

        items.append({
            "qas_id": qas_id,
            "q": q,
            "passages": passage_texts,
            "reader_outputs": reader_outputs,
            "reader_answers": reader_answers,
            "support_labels": support_labels,
            "useful_labels": useful_labels,
            "answer_correct": answer_correct,
            "reader_confidence": reader_conf,
            "reader_no_answer_prob": reader_no_answer,
            "retrieval_scores": fused_scores,
            "retrieval_ranks": ranks,
            "score_margins": margins,
            "gold_answer": gold_answer,
            "is_impossible": is_impossible,
            "answerable": answerable,
            "best_passage_id": best_idx,
        })
        count += 1
        if max_items is not None and count >= max_items:
            break

    return items
