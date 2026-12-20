"""CERV training loop (multi-task: support + usefulness + calibration).

The reader is trained separately and frozen during CERV training. CERV is
end-to-end differentiable within itself. Joint reader+CERV fine-tuning is an
ablation (see pipeline.py / run_experiment.py).
"""

from __future__ import annotations

import math
import os
from typing import List

import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from .cerv_module import CERVModule
from .cerv_types import CERVDataset, collate_cerv


class CERVTrainer:
    def __init__(self, model: CERVModule, tokenizer, device: str = "cpu"):
        self.model = model
        self.tokenizer = tokenizer
        self.device = torch.device(device)
        self.model.to(self.device)

    def _tokenize(self, questions, passages, answers, max_seq_len=384):
        input_ids_all = []
        attention_mask_all = []
        for q, p, a in zip(questions, passages, answers):
            q_toks = self.tokenizer.tokenize(q)
            p_toks = self.tokenizer.tokenize(p)
            a_toks = self.tokenizer.tokenize(a)
            max_p = max_seq_len - len(q_toks) - len(a_toks) - 4
            if max_p < 1:
                max_p = 1
            p_win = p_toks[:max_p]
            tokens = ["[CLS]"] + q_toks + ["[SEP]"] + p_win + ["[SEP]"] \
                + a_toks + ["[SEP]"]
            ids = self.tokenizer.convert_tokens_to_ids(tokens)
            mask = [1] * len(ids)
            pad = max_seq_len - len(ids)
            ids += [self.tokenizer.pad_token_id] * pad
            mask += [0] * pad
            input_ids_all.append(ids)
            attention_mask_all.append(mask)
        return (torch.tensor(input_ids_all, dtype=torch.long),
                torch.tensor(attention_mask_all, dtype=torch.long))

    def train(self, train_items: List[dict], val_items: List[dict],
              batch_size: int = 8, num_epochs: int = 3,
              learning_rate: float = 2e-5, warmup_ratio: float = 0.1,
              weight_decay: float = 0.01, gradient_accumulation_steps: int = 4,
              seed: int = 42,
              lambda_support: float = 1.0, lambda_useful: float = 1.0,
              lambda_calib: float = 1.0, lambda_qa: float = 1.0,
              use_ranking_loss: bool = False, ranking_margin: float = 0.1,
              output_dir: str = "cerv_checkpoint") -> dict:
        torch.manual_seed(seed)

        train_ds = CERVDataset(train_items)
        train_loader = DataLoader(train_ds, batch_size=batch_size,
                                  shuffle=True, collate_fn=collate_cerv)

        total_steps = math.ceil(len(train_loader) /
                                gradient_accumulation_steps) * num_epochs
        warmup_steps = int(total_steps * warmup_ratio)

        optimizer = AdamW(self.model.parameters(), lr=learning_rate,
                          weight_decay=weight_decay)
        scheduler = get_linear_schedule_with_warmup(
            optimizer, num_warmup_steps=warmup_steps,
            num_training_steps=total_steps)

        self.model.train()
        global_step = 0
        history = []

        for epoch in range(num_epochs):
            epoch_loss = 0.0
            n_batches = 0
            for step, batch in enumerate(train_loader):
                tokenized = self._tokenize(batch["questions"], batch["passages"],
                                           batch["answers"])
                input_ids_t = tokenized[0].to(self.device)
                mask_t = tokenized[1].to(self.device)

                offsets = batch["item_offsets"]
                n_items = batch["n_items"]

                outputs = self.model(
                    input_ids_t, mask_t, offsets,
                    reader_confidence=batch["reader_confidence"].to(self.device),
                    reader_no_answer_prob=batch["reader_no_answer_prob"].to(self.device),
                    retrieval_scores=batch["retrieval_scores"].to(self.device),
                    retrieval_ranks=batch["retrieval_ranks"].to(self.device),
                    score_margins=batch["score_margins"].to(self.device),
                    n_items=n_items,
                )

                loss_dict = self.model.compute_loss(
                    outputs,
                    support_labels=batch["support_labels"].to(self.device),
                    useful_labels=batch["useful_labels"].to(self.device),
                    answer_correct=batch["answer_correct"].to(self.device),
                    lambda_support=lambda_support,
                    lambda_useful=lambda_useful,
                    lambda_calib=lambda_calib,
                    lambda_qa=lambda_qa,
                    use_ranking_loss=use_ranking_loss,
                    ranking_margin=ranking_margin,
                )

                loss = loss_dict["loss"] / gradient_accumulation_steps
                loss.backward()
                epoch_loss += loss_dict["loss"].item()
                n_batches += 1

                if (step + 1) % gradient_accumulation_steps == 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()
                    global_step += 1

            avg_loss = epoch_loss / max(1, n_batches)
            val_metrics = self.evaluate(val_items, batch_size=batch_size)
            history.append({"epoch": epoch + 1, "train_loss": avg_loss,
                            **{"val_" + k: v for k, v in val_metrics.items()}})
            print(f"[cerv] epoch {epoch + 1}/{num_epochs} "
                  f"train_loss={avg_loss:.4f} "
                  f"val_brier={val_metrics.get('brier', 0):.4f} "
                  f"val_auroc={val_metrics.get('auroc', 0):.4f}")

        os.makedirs(output_dir, exist_ok=True)
        self.model.save(output_dir)
        return {"global_step": global_step, "history": history}

    @torch.no_grad()
    def evaluate(self, val_items: List[dict], batch_size: int = 8) -> dict:
        """Brier, ECE, AUROC over validation items (single forward per item)."""
        import numpy as np
        from sklearn.metrics import roc_auc_score

        self.model.eval()
        confidences = []
        labels = []
        for item in val_items:
            pred = self.model.predict_single(
                question=item["q"],
                passages=item["passages"],
                reader_outputs=item.get("reader_outputs", []),
                retrieval_scores=item.get("retrieval_scores",
                                          [0.0] * len(item["passages"])),
                retrieval_ranks=item.get("retrieval_ranks",
                                         list(range(len(item["passages"])))),
                score_margins=item.get("score_margins",
                                       [0.0] * len(item["passages"])),
                tokenizer=self.tokenizer,
                threshold=0.5,
            )
            confidences.append(pred.confidence)
            labels.append(item["answer_correct"])

        confidences = np.array(confidences, dtype=np.float64)
        labels = np.array(labels, dtype=np.float64)
        brier = float(((confidences - labels) ** 2).mean())
        try:
            auroc = float(roc_auc_score(labels, confidences)) \
                if len(np.unique(labels)) > 1 else float("nan")
        except Exception:
            auroc = float("nan")
        # ECE
        n_bins = 10
        bins = np.linspace(0, 1, n_bins + 1)
        ece = 0.0
        n = len(confidences)
        for i in range(n_bins):
            lo, hi = bins[i], bins[i + 1]
            if i == n_bins - 1:
                mask = (confidences >= lo) & (confidences <= hi)
            else:
                mask = (confidences >= lo) & (confidences < hi)
            if mask.sum() == 0:
                continue
            acc = float(labels[mask].mean())
            conf = float(confidences[mask].mean())
            ece += (mask.sum() / n) * abs(acc - conf)
        return {"brier": brier, "auroc": auroc, "ece": float(ece), "n": int(n)}
