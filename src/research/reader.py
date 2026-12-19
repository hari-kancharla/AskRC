"""DistilBERT extractive QA reader with no-answer (SQuAD v2 style).

Produces, per (question, passage) pair, a candidate answer span, start/end
probabilities, reader confidence, and a no-answer probability.
"""

from __future__ import annotations

import os
import re
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForQuestionAnswering,
    AutoTokenizer,
    default_data_collator,
)


class QAExample:
    """A single (question, passage, optional answer) example for the reader."""

    def __init__(
        self,
        qas_id: str,
        question: str,
        passage: str,
        passage_id: int,
        answer_text: Optional[str] = None,
        answer_start: Optional[int] = None,
        is_impossible: bool = False,
    ):
        self.qas_id = qas_id
        self.question = question
        self.passage = passage
        self.passage_id = passage_id
        self.answer_text = answer_text
        self.answer_start = answer_start
        self.is_impossible = is_impossible


class ReaderFeatures(Dataset):
    """Tokenized features for the DistilBERT QA reader."""

    def __init__(self, input_ids, attention_mask, start_positions, end_positions):
        self.input_ids = input_ids
        self.attention_mask = attention_mask
        self.start_positions = start_positions
        self.end_positions = end_positions

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, i):
        return {
            "input_ids": self.input_ids[i],
            "attention_mask": self.attention_mask[i],
            "start_positions": self.start_positions[i],
            "end_positions": self.end_positions[i],
        }


class DistilBERTReader:
    """DistilBERT extractive QA reader.

    For each (question, passage) pair it predicts a start and end token position
    over the concatenated [question][SEP][passage] input. A special no-answer
    prediction is placed at the [CLS] token (position 0) following SQuAD v2.

    Returns per passage:
      - answer_text: best span (or "" for no-answer)
      - start_prob, end_prob: softmax probabilities at chosen positions
      - confidence: start_prob * end_prob (reader's own confidence)
      - no_answer_prob: probability of no-answer
    """

    def __init__(self, model_name: str = "distilbert-base-uncased",
                 max_seq_len: int = 384, doc_stride: int = 128,
                 device: str = "cpu"):
        self.model_name = model_name
        self.max_seq_len = max_seq_len
        self.doc_stride = doc_stride
        self.device = torch.device(device)

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForQuestionAnswering.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()

    # -- training ---------------------------------------------------------

    def train(self, train_examples: List[QAExample],
              val_examples: Optional[List[QAExample]] = None,
              batch_size: int = 8, num_epochs: int = 3,
              learning_rate: float = 3e-5, warmup_ratio: float = 0.1,
              weight_decay: float = 0.01, gradient_accumulation_steps: int = 4,
              seed: int = 42,
              output_dir: Optional[str] = None) -> Dict:
        """Fine-tune the reader on extractive QA examples.

        train_examples must have answer_text/answer_start set (answerable) or
        is_impossible=True (unanswerable -> no-answer at [CLS]).
        """
        import math
        from torch.optim import AdamW
        from transformers import get_linear_schedule_with_warmup

        torch.manual_seed(seed)
        np.random.seed(seed)

        features = self._convert_examples_to_features(train_examples, is_training=True)
        train_loader = DataLoader(features, batch_size=batch_size,
                                  shuffle=True, collate_fn=default_data_collator)

        total_steps = math.ceil(len(train_loader) / gradient_accumulation_steps) * num_epochs
        warmup_steps = int(total_steps * warmup_ratio)

        optimizer = AdamW(self.model.parameters(), lr=learning_rate,
                          weight_decay=weight_decay)
        scheduler = get_linear_schedule_with_warmup(optimizer,
                                                    num_warmup_steps=warmup_steps,
                                                    num_training_steps=total_steps)

        self.model.train()
        global_step = 0

        for epoch in range(num_epochs):
            epoch_loss = 0.0
            for step, batch in enumerate(train_loader):
                batch = {k: v.to(self.device) for k, v in batch.items()}
                outputs = self.model(**batch)
                loss = outputs.loss / gradient_accumulation_steps
                loss.backward()

                epoch_loss += loss.item() * gradient_accumulation_steps

                if (step + 1) % gradient_accumulation_steps == 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()
                    global_step += 1

            print(f"[reader] epoch {epoch + 1}/{num_epochs} "
                  f"train_loss={epoch_loss / max(1, len(train_loader)):.4f}")

            if val_examples is not None:
                val_metrics = self.evaluate(val_examples, batch_size=batch_size)
                print(f"[reader] val  EM={val_metrics['em']:.3f} "
                      f"F1={val_metrics['f1']:.3f}")

        if output_dir:
            self.save(output_dir)
        return {"global_step": global_step}

    def _convert_examples_to_features(self, examples: List[QAExample],
                                      is_training: bool) -> ReaderFeatures:
        """Tokenize examples into start/end-position features (squad-style)."""
        input_ids_list: List[List[int]] = []
        attention_mask_list: List[List[int]] = []
        start_positions: List[int] = []
        end_positions: List[int] = []

        for ex in examples:
            question_tokens = self.tokenizer.tokenize(ex.question)
            passage_tokens = self.tokenizer.tokenize(ex.passage)

            max_tokens_for_passage = self.max_seq_len - len(question_tokens) - 3
            if max_tokens_for_passage < 1:
                max_tokens_for_passage = 1

            passage_window = passage_tokens[:max_tokens_for_passage]

            tokens = ["[CLS]"] + question_tokens + ["[SEP]"] + passage_window + ["[SEP]"]
            input_ids = self.tokenizer.convert_tokens_to_ids(tokens)
            attention_mask = [1] * len(input_ids)
            pad_len = self.max_seq_len - len(input_ids)
            input_ids += [self.tokenizer.pad_token_id] * pad_len
            attention_mask += [0] * pad_len

            input_ids_list.append(input_ids)
            attention_mask_list.append(attention_mask)

            if is_training and not ex.is_impossible and ex.answer_start is not None:
                prefix = ex.passage[:ex.answer_start]
                prefix_tokens = self.tokenizer.tokenize(prefix)
                answer_token_idx = len(prefix_tokens)
                q_offset = 1 + len(question_tokens) + 1
                start_pos = q_offset + answer_token_idx
                ans_toks = self.tokenizer.tokenize(ex.answer_text or "")
                end_pos = start_pos + len(ans_toks) - 1
                start_pos = min(start_pos, q_offset + len(passage_window) - 1)
                end_pos = min(end_pos, q_offset + len(passage_window) - 1)
                start_positions.append(start_pos)
                end_positions.append(end_pos)
            else:
                # No-answer at [CLS] (position 0)
                start_positions.append(0)
                end_positions.append(0)

        return ReaderFeatures(
            input_ids=torch.tensor(input_ids_list, dtype=torch.long),
            attention_mask=torch.tensor(attention_mask_list, dtype=torch.long),
            start_positions=torch.tensor(start_positions, dtype=torch.long),
            end_positions=torch.tensor(end_positions, dtype=torch.long),
        )

    # -- inference --------------------------------------------------------

    @torch.no_grad()
    def predict(self, question: str, passage: str) -> Dict:
        """Predict answer for a single (question, passage) pair."""
        return self._predict_single(question, passage)

    @torch.no_grad()
    def predict_batch(self, pairs: List[Tuple[str, str]]) -> List[Dict]:
        """Predict for many (question, passage) pairs."""
        return [self._predict_single(q, p) for q, p in pairs]

    def _predict_single(self, question: str, passage: str) -> Dict:
        question_tokens = self.tokenizer.tokenize(question)
        passage_tokens = self.tokenizer.tokenize(passage)
        max_tokens_for_passage = self.max_seq_len - len(question_tokens) - 3
        if max_tokens_for_passage < 1:
            max_tokens_for_passage = 1
        passage_window = passage_tokens[:max_tokens_for_passage]

        tokens = ["[CLS]"] + question_tokens + ["[SEP]"] + passage_window + ["[SEP]"]
        input_ids = self.tokenizer.convert_tokens_to_ids(tokens)
        attention_mask = [1] * len(input_ids)
        pad_len = self.max_seq_len - len(input_ids)
        input_ids += [self.tokenizer.pad_token_id] * pad_len
        attention_mask += [0] * pad_len

        input_ids_t = torch.tensor([input_ids], dtype=torch.long).to(self.device)
        attention_mask_t = torch.tensor([attention_mask], dtype=torch.long).to(self.device)

        outputs = self.model(input_ids=input_ids_t, attention_mask=attention_mask_t)
        start_logits = outputs.start_logits[0]
        end_logits = outputs.end_logits[0]

        start_probs = torch.softmax(start_logits, dim=-1)
        end_probs = torch.softmax(end_logits, dim=-1)

        # No-answer is position 0 ([CLS])
        no_answer_prob = float(start_probs[0] * end_probs[0])

        # Best span (exclude [CLS] at index 0; require start <= end)
        best_start, best_end, best_score = 0, 0, float("-inf")
        q_offset = 1 + len(question_tokens) + 1
        passage_start_idx = q_offset
        passage_end_idx = q_offset + len(passage_window) - 1
        for s in range(passage_start_idx, passage_end_idx + 1):
            for e in range(s, min(passage_end_idx, s + 64) + 1):
                score = float(start_probs[s] * end_probs[e])
                if score > best_score:
                    best_start, best_end, best_score = s, e, score

        if best_start == 0 or best_score <= no_answer_prob:
            return {
                "answer_text": "",
                "start_prob": float(start_probs[0]),
                "end_prob": float(end_probs[0]),
                "confidence": no_answer_prob,
                "no_answer_prob": no_answer_prob,
                "is_no_answer": True,
                "passage_start": passage_start_idx,
                "passage_end": passage_end_idx,
            }

        answer_tokens = self.tokenizer.convert_ids_to_tokens(
            input_ids[best_start:best_end + 1]
        )
        answer_text = self.tokenizer.convert_tokens_to_string(answer_tokens)

        return {
            "answer_text": answer_text,
            "start_prob": float(start_probs[best_start]),
            "end_prob": float(end_probs[best_end]),
            "confidence": best_score,
            "no_answer_prob": no_answer_prob,
            "is_no_answer": False,
            "passage_start": passage_start_idx,
            "passage_end": passage_end_idx,
        }

    def save(self, output_dir: str) -> None:
        os.makedirs(output_dir, exist_ok=True)
        self.model.save_pretrained(output_dir)
        self.tokenizer.save_pretrained(output_dir)

    @classmethod
    def load(cls, output_dir: str, device: str = "cpu") -> "DistilBERTReader":
        obj = cls(model_name=output_dir, device=device)
        return obj

    # -- evaluation -------------------------------------------------------

    @staticmethod
    def _normalize(s: str) -> str:
        s = s.lower()
        s = re.sub(r"\b(a|an|the)\b", " ", s)
        s = re.sub(r"[^a-z0-9 ]", " ", s)
        s = re.sub(r"\s+", " ", s).strip()
        return s

    @classmethod
    def _exact_match(cls, pred: str, gold: str) -> float:
        return 1.0 if cls._normalize(pred) == cls._normalize(gold) else 0.0

    @classmethod
    def _f1(cls, pred: str, gold: str) -> float:
        p_toks = cls._normalize(pred).split()
        g_toks = cls._normalize(gold).split()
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

    def evaluate(self, examples: List[QAExample], batch_size: int = 8) -> Dict:
        """Evaluate EM/F1 on a list of QAExamples (each with one passage)."""
        ems, f1s = [], []
        for ex in examples:
            out = self.predict(ex.question, ex.passage)
            pred = out["answer_text"]
            golds = [ex.answer_text] if ex.answer_text else []
            if ex.is_impossible:
                golds = [""]
            if not golds:
                continue
            em = max(self._exact_match(pred, g) for g in golds)
            f1 = max(self._f1(pred, g) for g in golds)
            ems.append(em)
            f1s.append(f1)
        return {
            "em": float(np.mean(ems)) if ems else 0.0,
            "f1": float(np.mean(f1s)) if f1s else 0.0,
            "n": len(ems),
        }
